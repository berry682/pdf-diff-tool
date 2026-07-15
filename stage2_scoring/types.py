"""Stage 2 data model.

Five dataclasses, all JSON-round-trippable:

* :class:`Candidate`     — one cross-side neighbour of a residual chunk, with score.
* :class:`LLMPackage`    — an uncertain case handed to Stage 3 (kind verify/select).
* :class:`MatchPair`     — a confidently matched original<->revision pair.
* :class:`Verdict`       — a confidently classified single (orphan) chunk.
* :class:`ScoringResult` — the whole stage output, with all buckets + stats.

Design choices reflected here:

* Chunks are referenced by ``(doc_id, index)`` — ``index`` is the Stage-1
  0-based ordinal and is unique within a document.  We also carry the chunk
  ``text`` so Stage-3 packages are self-contained (no store lookup required).
* No tuples are stored (only primitives, lists, and nested dataclasses), so
  every type round-trips through JSON exactly.  ``section_path`` is therefore
  represented as ``list[str]`` rather than the Stage-1 ``tuple``.
* ``MatchPair`` carries confidently-matched *pairs* (the ``unchanged`` bucket —
  the only bucket Stage 2 auto-labels for pairs; every non-exact match is
  deferred to the LLM); ``Verdict`` carries confidently-classified *single*
  chunks (the ``added`` and ``removed`` orphan buckets).

Each class provides ``to_dict`` / ``from_dict`` so ``ScoringResult`` can
reconstruct its nested structure on load (the ingestion store relies on the same
convention for its own round-tripping).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

from stage2_scoring.config import SCORING_VERSION, STAGE_NAME

# --- Label / kind vocabularies (documented constants, not enums, to keep the
# JSON plain and the repo's "strings in dataclasses" style) ------------------
LABEL_UNCHANGED = "unchanged"
LABEL_ADDED = "added"
LABEL_REMOVED = "removed"

KIND_VERIFY = "verify"
KIND_SELECT = "select"


@dataclass
class Candidate:
    """A cross-side neighbour of a residual chunk, with similarity score.

    ``rank`` is 1-based within the source chunk's candidate list.  ``lexical``
    stays ``None`` until something computes it (currently only verify packages
    do), so we never imply a lexical ratio we did not measure.
    """

    doc_id: str          # document the candidate chunk belongs to
    index: int           # Stage-1 ordinal of the candidate chunk within its doc
    text: str            # candidate chunk text (keeps Stage-3 packages self-contained)
    cosine: float        # cosine similarity to the source chunk
    rank: int = 0        # 1-based rank within the source chunk's candidate list
    lexical: float | None = None  # difflib ratio, if measured

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Candidate":
        return cls(**d)


@dataclass
class LLMPackage:
    """An uncertain case packaged for Stage 3.

    * ``kind == "verify"``: a single candidate (a mutual-best pair at/above the
      floor that did not auto-label).  Stage 3 confirms or denies.
    * ``kind == "select"``: top-k candidates (at/above floor but not mutual
      rank-1).  Stage 3 picks one or none.

    ``allow_none`` is always True so Stage 3 may deny every candidate.
    """

    package_id: str            # stable id (e.g. "O12" / "R7"), unique within a result
    kind: str                  # KIND_VERIFY | KIND_SELECT
    source_doc_id: str         # document the source chunk belongs to
    source_index: int          # Stage-1 ordinal of the source chunk
    source_text: str           # source chunk text
    candidates: list[Candidate] = field(default_factory=list)
    allow_none: bool = True

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "LLMPackage":
        data = dict(d)
        data["candidates"] = [Candidate.from_dict(c) for c in data.get("candidates", [])]
        return cls(**data)


@dataclass
class MatchPair:
    """A confidently-matched original<->revision pair.

    Used for the ``unchanged`` bucket only (exact hash match): ``content_hash``
    is set and ``cosine``/``lexical`` stay ``None``.  (The optional score fields
    are retained for JSON stability and future use; Stage 2 no longer produces
    scored pairs — every non-exact match is deferred to the LLM.)
    """

    original_index: int          # Stage-1 ordinal in the original document
    revision_index: int          # Stage-1 ordinal in the revision document
    label: str                   # LABEL_UNCHANGED
    cosine: float | None = None  # None for exact-hash matches
    lexical: float | None = None # None for exact-hash matches
    content_hash: str = ""       # set for exact-hash matches; "" otherwise

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "MatchPair":
        return cls(**d)


@dataclass
class Verdict:
    """A confidently-classified single (orphan) chunk.

    Used for the ``added`` bucket (revision-side orphan) and the ``removed``
    bucket (original-side orphan).  The side is implied by which bucket holds
    it and by ``label``; ``doc_id`` makes the JSON self-describing.
    """

    doc_id: str       # document the orphan chunk belongs to
    index: int        # Stage-1 ordinal of the orphan chunk
    label: str        # LABEL_ADDED | LABEL_REMOVED
    text: str = ""    # orphan chunk text, for reporting

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Verdict":
        return cls(**d)


@dataclass
class ScoringResult:
    """The complete Stage-2 output, written to disk as one JSON file.

    Mirrors the Stage-1 manifest style: a ``stage``/``version`` stamp, a
    ``config`` snapshot, and ``created_at`` as the *only* timestamp (never folded
    into any hash or score).  Holds every classification bucket plus the
    boundary-suspect counters and a free-form ``stats`` dict.
    """

    # --- Provenance / manifest header -------------------------------------
    version: str
    stage: str
    original_doc_id: str
    revision_doc_id: str
    config: dict                 # ScoringConfig snapshot (dataclasses.asdict)
    created_at: str              # ISO-8601; the only timestamp in the result

    # --- Certain classifications ------------------------------------------
    unchanged: list[MatchPair] = field(default_factory=list)
    added: list[Verdict] = field(default_factory=list)
    removed: list[Verdict] = field(default_factory=list)

    # --- Uncertain cases handed to Stage 3 --------------------------------
    verify_packages: list[LLMPackage] = field(default_factory=list)
    select_packages: list[LLMPackage] = field(default_factory=list)

    # --- Boundary guard (v1: counted only) --------------------------------
    boundary_suspect_count: int = 0
    # Flagged candidate pairs as [original_index, revision_index] lists
    # (lists, not tuples, so the field round-trips through JSON exactly).
    boundary_suspect_pairs: list[list[int]] = field(default_factory=list)

    # --- Free-form counters / stats ---------------------------------------
    stats: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Serialize to a plain dict (nested dataclasses handled recursively)."""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ScoringResult":
        """Reconstruct, rebuilding nested dataclasses from their dicts."""
        data = dict(d)
        data["unchanged"] = [MatchPair.from_dict(x) for x in data.get("unchanged", [])]
        data["added"] = [Verdict.from_dict(x) for x in data.get("added", [])]
        data["removed"] = [Verdict.from_dict(x) for x in data.get("removed", [])]
        data["verify_packages"] = [LLMPackage.from_dict(x) for x in data.get("verify_packages", [])]
        data["select_packages"] = [LLMPackage.from_dict(x) for x in data.get("select_packages", [])]
        # boundary_suspect_pairs: JSON arrays load back as lists already.
        data["boundary_suspect_pairs"] = [list(p) for p in data.get("boundary_suspect_pairs", [])]
        return cls(**data)

    @classmethod
    def empty(
        cls,
        original_doc_id: str,
        revision_doc_id: str,
        config: dict,
        created_at: str,
    ) -> "ScoringResult":
        """Construct a result with the manifest header filled and empty buckets."""
        return cls(
            version=SCORING_VERSION,
            stage=STAGE_NAME,
            original_doc_id=original_doc_id,
            revision_doc_id=revision_doc_id,
            config=config,
            created_at=created_at,
        )
