"""Stage 3 data model — the adjudicated final diff.

Three dataclasses, all JSON-round-trippable (``to_dict`` / ``from_dict``, matching
the Stage-1/Stage-2 convention):

* :class:`Change`             — one classified chunk (or pair), in one final bucket.
* :class:`PackageVerdict`     — the raw LLM decision for one package (audit trail).
* :class:`AdjudicationResult` — the whole stage output: four buckets + verdicts + stats.

Final label vocabulary (only these four):

* ``unchanged`` — an exact-hash pair (``source="hash"``) OR a textual edit the LLM
  judged meaning-preserving (``source="llm"``).
* ``changed``   — a matched pair the LLM judged a real, meaningful change.
* ``added``     — a revision-only chunk (Stage-2 orphan, or a rejected candidate).
* ``removed``   — an original-only chunk (Stage-2 orphan, or a rejected source).

The output is **bucketed**: :class:`AdjudicationResult` holds one list per label.
Every :class:`Change` carries ``source`` so a downstream frontend / Stage-4 human
review can tell how certain each call is:

* ``"hash"``    — a Stage-2 exact content-hash match (machine-certain ``unchanged``).
* ``"scoring"`` — a Stage-2 floor-based orphan (machine-certain ``added``/``removed``;
  no cross-side neighbour cleared the similarity floor, so no LLM call was needed).
* ``"llm"``     — resolved by the Stage-3 adjudicator (carries the model's ``reason``).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

from stage3_adjudication.config import STAGE3_VERSION, STAGE_NAME

# --- Final label vocabulary (documented constants, plain strings) -----------
LABEL_UNCHANGED = "unchanged"
LABEL_CHANGED = "changed"
LABEL_ADDED = "added"
LABEL_REMOVED = "removed"

# --- Provenance of a change ------------------------------------------------
SOURCE_HASH = "hash"        # exact Stage-1 content-hash match (machine-certain)
SOURCE_SCORING = "scoring"  # Stage-2 floor-based orphan (machine-certain add/remove)
SOURCE_LLM = "llm"          # resolved by the Stage-3 adjudicator


@dataclass
class Change:
    """One classified chunk (orphan) or pair, in exactly one final bucket.

    Index/text fields are populated per side: a ``changed``/``unchanged`` pair sets
    both sides; an ``added`` sets only the revision side; a ``removed`` only the
    original side.  ``None`` marks the absent side.
    """

    label: str                          # one of the four LABEL_* constants
    source: str                         # SOURCE_HASH | SOURCE_LLM
    original_index: int | None = None   # Stage-1 ordinal in the original doc
    revision_index: int | None = None   # Stage-1 ordinal in the revision doc
    original_text: str | None = None
    revision_text: str | None = None
    cosine: float | None = None         # similarity of the pair, when known
    package_id: str | None = None       # the LLMPackage this came from, if any
    reason: str | None = None           # the LLM's short justification, if any

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Change":
        return cls(**d)


@dataclass
class PackageVerdict:
    """The raw decision for one adjudicated package — kept for auditability.

    Mirrors what the LLM returned (and doubles as the disk-cached value), so a
    reviewer can trace every final label back to a model call.  ``from_cache`` is
    set at assembly time, not persisted as part of the verdict itself.
    """

    package_id: str            # the LLMPackage id (e.g. "O12" / "R7")
    kind: str                  # scoring KIND_VERIFY | KIND_SELECT
    verdict: dict              # the parsed JSON the model returned
    final_labels: list[str] = field(default_factory=list)  # labels this produced
    from_cache: bool = False   # True when served from the verdict cache

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "PackageVerdict":
        return cls(**d)


@dataclass
class AdjudicationResult:
    """The complete Stage-3 output, written to disk as one JSON file.

    Mirrors the Stage-2 manifest style: a ``stage``/``version`` stamp, a ``config``
    snapshot, and ``created_at`` as the *only* timestamp.  Holds the four final
    buckets, the per-package verdict audit trail, and a free-form ``stats`` dict.
    """

    # --- Provenance / manifest header -------------------------------------
    version: str
    stage: str
    original_doc_id: str
    revision_doc_id: str
    config: dict                 # Stage3Config snapshot (dataclasses.asdict)
    created_at: str              # ISO-8601; the only timestamp in the result

    # --- Final buckets (each a list of Change) ----------------------------
    unchanged: list[Change] = field(default_factory=list)
    changed: list[Change] = field(default_factory=list)
    added: list[Change] = field(default_factory=list)
    removed: list[Change] = field(default_factory=list)

    # --- Audit trail: one verdict per adjudicated package -----------------
    verdicts: list[PackageVerdict] = field(default_factory=list)

    # --- Free-form counters / stats ---------------------------------------
    stats: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "AdjudicationResult":
        data = dict(d)
        for bucket in ("unchanged", "changed", "added", "removed"):
            data[bucket] = [Change.from_dict(x) for x in data.get(bucket, [])]
        data["verdicts"] = [PackageVerdict.from_dict(x) for x in data.get("verdicts", [])]
        return cls(**data)

    @classmethod
    def empty(
        cls,
        original_doc_id: str,
        revision_doc_id: str,
        config: dict,
        created_at: str,
    ) -> "AdjudicationResult":
        """Construct a result with the manifest header filled and empty buckets."""
        return cls(
            version=STAGE3_VERSION,
            stage=STAGE_NAME,
            original_doc_id=original_doc_id,
            revision_doc_id=revision_doc_id,
            config=config,
            created_at=created_at,
        )
