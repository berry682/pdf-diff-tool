"""Build a synthetic revision (plus ground truth) from an original chunk list.

Given a list of Stage-1 :class:`~stage1_ingestion.models.Chunk` objects, we apply a set
of *known* edit operations to produce a revision and record exactly what each
operation should map to, so the evaluator can score the pipeline's output against
the truth:

* **insert N**   — N brand-new chunks with text unlike any original
                   (ground truth: ``added``).
* **delete M**   — drop M original chunks
                   (ground truth: ``removed``).
* **modify K**   — edit K original chunks by a controlled fraction of their
                   tokens (ground truth: ``changed`` — same original<->revision
                   pairing, different text/hash).
* **move P**     — relocate P surviving chunks to a different position.  Moves do
                   *not* change a chunk's label (hash matching is order-
                   independent); they exist to prove order-independence.

Determinism: everything is driven by a single seeded :class:`random.Random`, and
operations are applied in a fixed order, so the same ``(original, config)`` always
yields the same revision and ground truth.

The revision chunks are hashed with the real Stage-1 hasher
(:func:`stage1_ingestion.hashing.add_hashes`), so unchanged chunks keep a hash identical
to their original (and will exact-match), while modified/inserted chunks get
fresh hashes (and fall through to the residual/embedding path).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from stage1_ingestion.hashing import add_hashes
from stage1_ingestion.models import Chunk

# A small bank of words used to fabricate original and inserted chunk text.
_WORDS = (
    "system module interface protocol buffer payload latency throughput "
    "schema record cursor session token policy quota region cluster replica "
    "checksum gateway pipeline backlog rollout cohort manifest residual vector"
).split()


@dataclass
class SynthConfig:
    """Knobs controlling the synthetic transformation.

    Counts must each be ``<= len(original)`` where they consume originals
    (delete + modify together must not exceed the document length).
    """

    n_insert: int = 3            # brand-new chunks -> added
    n_delete: int = 2            # dropped originals -> removed
    n_modify: int = 4            # edited originals -> changed
    n_move: int = 2              # relocated survivors (label-preserving)
    edit_size: float = 0.25      # fraction of a chunk's tokens changed on modify
    seed: int = 0


@dataclass
class GroundTruth:
    """The true mapping produced by :func:`synthesize_revision`.

    Pairs are ``(original_index, revision_index)``; orphan buckets are bare
    indices into their own document.
    """

    unchanged_pairs: list[tuple[int, int]] = field(default_factory=list)
    changed_pairs: list[tuple[int, int]] = field(default_factory=list)
    added: list[int] = field(default_factory=list)      # revision indices
    removed: list[int] = field(default_factory=list)    # original indices


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def build_original(n: int, doc_id: str = "orig", seed: int = 0) -> list[Chunk]:
    """Fabricate a deterministic original document of ``n`` distinct chunks.

    Useful for demos/tests when no real Stage-1 store is at hand.  Each chunk's
    text embeds its index so all chunks are unique (no accidental hash matches).
    """
    rng = random.Random(seed)
    chunks: list[Chunk] = []
    for i in range(n):
        body = " ".join(rng.choice(_WORDS) for _ in range(8))
        text = f"Paragraph {i}: {body}."
        chunks.append(
            Chunk(
                doc_id=doc_id,
                index=i,
                text=text,
                section_path=(f"Section {i // 4}",),
                page_no=i // 5,
                char_start=0,
                char_end=len(text),
            )
        )
    return add_hashes(chunks)


def _edit_text(text: str, rng: random.Random, edit_size: float) -> str:
    """Return a controlled edit of ``text``: replace a fraction of its tokens.

    At least one token is always changed, so the result never hash-matches the
    original.  Replacement tokens are drawn from the word bank, keeping the edit
    lexically local (small ``edit_size`` -> high lexical ratio / "minor" change).
    """
    tokens = text.split()
    if not tokens:
        return text + " edited"
    n_edit = max(1, round(edit_size * len(tokens)))
    # Evenly spaced positions for reproducibility regardless of token count.
    positions = sorted(rng.sample(range(len(tokens)), min(n_edit, len(tokens))))
    for p in positions:
        tokens[p] = rng.choice(_WORDS)
    edited = " ".join(tokens)
    return edited if edited != text else edited + " edited"


@dataclass
class _Entry:
    """A revision slot before final indices are assigned."""

    text: str
    section_path: tuple[str, ...]
    page_no: int
    orig_index: int | None        # None for inserted chunks
    label: str                    # "unchanged" | "changed" | "added"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def synthesize_revision(
    original: list[Chunk],
    revision_doc_id: str = "rev",
    *,
    config: SynthConfig | None = None,
) -> tuple[list[Chunk], GroundTruth]:
    """Produce a synthetic revision of ``original`` and its ground truth.

    Args:
        original: Stage-1 chunks of the original document.
        revision_doc_id: ``doc_id`` to stamp on the produced revision chunks.
        config: Operation counts / edit size / seed.

    Returns:
        ``(revision_chunks, ground_truth)``.  ``revision_chunks`` are hashed and
        re-indexed ``0..len-1`` in final reading order.

    Raises:
        ValueError: if delete + modify exceed the number of original chunks.
    """
    if config is None:
        config = SynthConfig()
    n = len(original)
    if config.n_delete + config.n_modify > n:
        raise ValueError(
            f"n_delete + n_modify ({config.n_delete + config.n_modify}) "
            f"exceeds original length ({n})"
        )

    rng = random.Random(config.seed)

    # 1. Partition original indices into delete / modify / keep (disjoint).
    shuffled = list(range(n))
    rng.shuffle(shuffled)
    delete_set = set(shuffled[: config.n_delete])
    modify_set = set(shuffled[config.n_delete : config.n_delete + config.n_modify])

    # 2. Walk originals in order, dropping deletes and editing modifies.
    entries: list[_Entry] = []
    for oc in original:
        if oc.index in delete_set:
            continue  # removed
        if oc.index in modify_set:
            entries.append(_Entry(
                text=_edit_text(oc.text, rng, config.edit_size),
                section_path=oc.section_path,
                page_no=oc.page_no,
                orig_index=oc.index,
                label="changed",
            ))
        else:
            entries.append(_Entry(
                text=oc.text,
                section_path=oc.section_path,
                page_no=oc.page_no,
                orig_index=oc.index,
                label="unchanged",
            ))

    # 3. Moves: relocate P survivors (label-preserving).  Pop then re-insert at a
    #    new random position so hash matching must recover them out of order.
    for _ in range(min(config.n_move, max(0, len(entries) - 1))):
        src = rng.randrange(len(entries))
        item = entries.pop(src)
        dst = rng.randrange(len(entries) + 1)
        entries.insert(dst, item)

    # 4. Inserts: N new chunks with unique text, placed at random positions.
    for k in range(config.n_insert):
        body = " ".join(rng.choice(_WORDS) for _ in range(8))
        text = f"Inserted {k} {revision_doc_id}: {body}."  # unique, won't hash-match
        pos = rng.randrange(len(entries) + 1)
        entries.insert(pos, _Entry(
            text=text,
            section_path=("Inserted",),
            page_no=0,
            orig_index=None,
            label="added",
        ))

    # 5. Assign final revision indices and build hashed chunks + ground truth.
    gt = GroundTruth()
    revision: list[Chunk] = []
    for ri, e in enumerate(entries):
        revision.append(Chunk(
            doc_id=revision_doc_id,
            index=ri,
            text=e.text,
            section_path=e.section_path,
            page_no=e.page_no,
            char_start=0,
            char_end=len(e.text),
        ))
        if e.label == "unchanged":
            gt.unchanged_pairs.append((e.orig_index, ri))  # type: ignore[arg-type]
        elif e.label == "changed":
            gt.changed_pairs.append((e.orig_index, ri))    # type: ignore[arg-type]
        else:  # added
            gt.added.append(ri)

    gt.removed = sorted(delete_set)
    # Deterministic ordering of the pair lists (by original then revision index).
    gt.unchanged_pairs.sort()
    gt.changed_pairs.sort()
    gt.added.sort()

    return add_hashes(revision), gt
