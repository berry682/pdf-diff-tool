"""Exact content-hash matching — the first pass of Stage 2.

Implements locked design decision #2: exact hash matching is **multiset and
instance-aware**.

* Equal ``content_hash`` means ``unchanged``.
* A hash may occur multiple times on each side.  We pair ``min(count)``
  instances; any surplus instances (the side with more copies) fall through to
  the residual set, which is what later stages (embedding/similarity) operate on.
* When a hash's counts differ across the two documents, instances are paired in
  ``(section_path, index)`` order so the pairing is deterministic and stable.

Only the residual chunks are ever embedded downstream — never the full document.

Robustness note (a decision, see step report): a chunk with an *empty*
``content_hash`` is treated as "not hashed" and routed straight to the residual
set rather than being matched.  Empty hashes would otherwise all compare equal
and produce spurious "unchanged" matches.  Stage 1 always populates the hash, so
this only guards against malformed input.
"""

from __future__ import annotations

from collections import defaultdict

from stage1_ingestion.models import Chunk
from stage2_scoring.types import LABEL_UNCHANGED, MatchPair


def _instance_sort_key(chunk: Chunk) -> tuple[tuple[str, ...], int]:
    """Order instances of one hash by ``(section_path, index)`` (decision #2)."""
    return (chunk.section_path, chunk.index)


def match_by_hash(
    original: list[Chunk],
    revision: list[Chunk],
) -> tuple[list[MatchPair], list[Chunk], list[Chunk]]:
    """Pair chunks with identical content hashes, instance-aware.

    Args:
        original: Stage-1 chunks of the document labeled "original".
        revision: Stage-1 chunks of the document labeled "revision".

    Returns:
        ``(unchanged_pairs, residual_original, residual_revision)`` where

        * ``unchanged_pairs`` is a list of :class:`~stage2_scoring.types.MatchPair`
          labeled ``unchanged`` (``content_hash`` set; ``cosine``/``lexical``
          left ``None``), sorted by ``(original_index, revision_index)``.
        * ``residual_original`` / ``residual_revision`` are the chunks left
          unmatched on each side, each sorted by ``index`` (document order).
    """
    # Bucket each side's chunks by content hash.  defaultdict keeps insertion
    # order within a bucket, but we sort explicitly below for determinism.
    orig_by_hash: dict[str, list[Chunk]] = defaultdict(list)
    rev_by_hash: dict[str, list[Chunk]] = defaultdict(list)

    residual_original: list[Chunk] = []
    residual_revision: list[Chunk] = []

    for chunk in original:
        if chunk.content_hash:
            orig_by_hash[chunk.content_hash].append(chunk)
        else:
            residual_original.append(chunk)  # unhashed -> never matched
    for chunk in revision:
        if chunk.content_hash:
            rev_by_hash[chunk.content_hash].append(chunk)
        else:
            residual_revision.append(chunk)

    pairs: list[MatchPair] = []

    # Iterate hashes in sorted order so pair construction is deterministic.
    for content_hash in sorted(set(orig_by_hash) | set(rev_by_hash)):
        o_instances = sorted(orig_by_hash.get(content_hash, ()), key=_instance_sort_key)
        r_instances = sorted(rev_by_hash.get(content_hash, ()), key=_instance_sort_key)

        # Pair the first min(counts) instances; the rest are surplus.
        paired = min(len(o_instances), len(r_instances))
        for i in range(paired):
            pairs.append(
                MatchPair(
                    original_index=o_instances[i].index,
                    revision_index=r_instances[i].index,
                    label=LABEL_UNCHANGED,
                    content_hash=content_hash,
                )
            )
        residual_original.extend(o_instances[paired:])
        residual_revision.extend(r_instances[paired:])

    # Stable, deterministic output ordering.
    pairs.sort(key=lambda p: (p.original_index, p.revision_index))
    residual_original.sort(key=lambda c: c.index)
    residual_revision.sort(key=lambda c: c.index)

    return pairs, residual_original, residual_revision
