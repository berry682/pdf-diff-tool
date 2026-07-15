"""Core matcher — turns residuals + similarity into classifications and packages.

Implements locked design decisions #5, #6, #7, #10.

Per-residual logic (a residual is referred to by its *position* in the residual
list; the similarity top-k is position-indexed, while the emitted records use the
Stage-1 ``chunk.index``):

* **Floor is existence (#5).**  A residual whose best cross-side neighbour scores
  below ``config.floor`` (or has no neighbour at all) is an orphan:
  ``removed`` on the original side, ``added`` on the revision side.  Top-k only
  sizes candidate lists; it never decides existence.

* **Pairing (#6).**
  - *Mutual best* (each is the other's rank-1) and at/above floor → one candidate
    handed to Stage 3 as a ``verify`` package.  Stage 2 auto-labels no pair
    except exact-hash ``unchanged``; every non-exact match is the LLM's call.
  - At/above floor but *not* mutual rank-1 → a ``select`` package carrying the
    top-k candidates that are at/above the floor.

* **No reconciliation (#9).**  A revision residual that is not part of a mutual
  pair gets its *own* ``select`` package even if its candidates are already
  claimed elsewhere.  Mutual pairs are emitted once (from the original side); the
  revision side detects the mutual relationship and skips to avoid duplicating
  that single pair.

* **Boundary guard, counted only (#10).**  For every *candidate pair* (mutual
  pairs plus each source→candidate pair inside a package) we compute a cheap
  length ratio and a substring-containment flag, COUNT how many trip the guard,
  and record the flagged ``[original_index, revision_index]`` ids.  Nothing else
  is done with them in v1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from stage1_ingestion.models import Chunk
from stage2_scoring.config import ScoringConfig
from stage2_scoring.lexical import lexical_ratio
from stage2_scoring.similarity import SimilarityResult
from stage2_scoring.types import (
    KIND_SELECT,
    KIND_VERIFY,
    LABEL_ADDED,
    LABEL_REMOVED,
    Candidate,
    LLMPackage,
    Verdict,
)


@dataclass
class PairingResult:
    """Everything the matcher emits, ready for ``route`` to assemble."""

    verify_packages: list[LLMPackage] = field(default_factory=list)
    select_packages: list[LLMPackage] = field(default_factory=list)
    added: list[Verdict] = field(default_factory=list)      # revision-side orphans
    removed: list[Verdict] = field(default_factory=list)    # original-side orphans
    boundary_suspect_count: int = 0
    boundary_suspect_pairs: list[list[int]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Boundary guard (decision #10) — cheap heuristics, counted only.
# ---------------------------------------------------------------------------

def _length_ratio(a: str, b: str) -> float:
    """Return min(len)/max(len) of two strings (1.0 when both empty)."""
    la, lb = len(a), len(b)
    longest = max(la, lb)
    if longest == 0:
        return 1.0
    return min(la, lb) / longest


def is_boundary_suspect(a: str, b: str, config: ScoringConfig) -> bool:
    """True if a candidate pair looks like a chunk-boundary mismatch.

    Two cheap signals (either trips the flag):

    * **Length ratio**: the shorter text is less than
      ``config.boundary_length_ratio`` of the longer one.
    * **Containment**: the shorter text is a substring of the longer one, and is
      at least ``config.boundary_containment_min_chars`` long (the length guard
      avoids flagging trivially-contained short strings).

    This only *describes* a pair; v1 does nothing with it beyond counting.
    """
    if _length_ratio(a, b) < config.boundary_length_ratio:
        return True
    shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
    if len(shorter) >= config.boundary_containment_min_chars and shorter in longer:
        return True
    return False


def _collect_candidates(
    neighbours: list[int],
    scores: list[float],
    candidate_chunks: list[Chunk],
    floor: float,
    record: Callable[[Chunk], None],
) -> list[Candidate]:
    """Build the at/above-floor candidate list for one ``select`` package.

    Walks the ranked neighbours (best first) until the floor is crossed — scores
    are descending, so the first sub-floor score ends the list — emitting one
    1-based-ranked :class:`Candidate` per kept neighbour and registering each as
    a candidate pair via ``record`` (for the boundary guard).  Shared by both the
    original- and revision-sourced select paths so the rank/floor logic lives once.
    """
    cands: list[Candidate] = []
    for pos, score in zip(neighbours, scores):
        if score < floor:
            break
        cc = candidate_chunks[pos]
        cands.append(Candidate(cc.doc_id, cc.index, cc.text,
                               cosine=float(score), rank=len(cands) + 1))
        record(cc)
    return cands


# ---------------------------------------------------------------------------
# Main matcher
# ---------------------------------------------------------------------------

def pair_residuals(
    residual_original: list[Chunk],
    residual_revision: list[Chunk],
    similarity: SimilarityResult,
    config: ScoringConfig,
) -> PairingResult:
    """Classify residuals and build Stage-3 packages.

    Args:
        residual_original: Original-side residual chunks (post hash-match), in
            the same order as the rows of ``similarity``.
        residual_revision: Revision-side residual chunks, in the same order as
            the columns of ``similarity``.
        similarity: Output of :func:`stage2_scoring.similarity.compute_similarity`
            (row_topk = original→revision, col_topk = revision→original).
        config: Scoring thresholds.

    Returns:
        A :class:`PairingResult`.
    """
    result = PairingResult()

    row_idx = similarity.row_topk.indices   # row_idx[i] = ranked revision positions
    row_sc = similarity.row_topk.scores
    col_idx = similarity.col_topk.indices   # col_idx[j] = ranked original positions
    col_sc = similarity.col_topk.scores

    floor = config.floor

    # Candidate pairs (orig_index, rev_index) -> (orig_text, rev_text) for the
    # boundary guard.  A dict dedupes pairs that surface from both directions.
    candidate_pairs: dict[tuple[int, int], tuple[str, str]] = {}

    def _record_pair(o_chunk: Chunk, r_chunk: Chunk) -> None:
        candidate_pairs.setdefault(
            (o_chunk.index, r_chunk.index), (o_chunk.text, r_chunk.text)
        )

    # --- Original side: orphans (removed), mutual pairs, and select packages --
    for i, oc in enumerate(residual_original):
        neighbours = row_idx[i]
        # No neighbour at/above the floor -> removed (decision #5).
        if not neighbours or row_sc[i][0] < floor:
            result.removed.append(Verdict(oc.doc_id, oc.index, LABEL_REMOVED, oc.text))
            continue

        best_j = neighbours[0]
        best_score = row_sc[i][0]
        rc = residual_revision[best_j]
        # Mutual best iff the revision rank-1 of best_j points back to i.
        mutual = bool(col_idx[best_j]) and col_idx[best_j][0] == i

        if mutual:
            # Mutual-best, at/above floor: a single-candidate verify package.
            # Stage 2 no longer auto-labels these — the LLM decides changed vs
            # unchanged (or not-a-match).  ``lexical`` rides along as a cheap hint.
            lexical = lexical_ratio(oc.text, rc.text)
            _record_pair(oc, rc)
            cand = Candidate(rc.doc_id, rc.index, rc.text,
                             cosine=best_score, rank=1, lexical=lexical)
            result.verify_packages.append(
                LLMPackage(f"O{oc.index}", KIND_VERIFY,
                           oc.doc_id, oc.index, oc.text, [cand])
            )
        else:
            # At/above floor but not mutual rank-1 -> select package with the
            # top-k revision candidates that clear the floor.
            cands = _collect_candidates(
                neighbours, row_sc[i], residual_revision, floor,
                lambda rcj: _record_pair(oc, rcj),
            )
            result.select_packages.append(
                LLMPackage(f"O{oc.index}", KIND_SELECT,
                           oc.doc_id, oc.index, oc.text, cands)
            )

    # --- Revision side: orphans (added) and revision-sourced select packages --
    for j, rc in enumerate(residual_revision):
        neighbours = col_idx[j]
        if not neighbours or col_sc[j][0] < floor:
            result.added.append(Verdict(rc.doc_id, rc.index, LABEL_ADDED, rc.text))
            continue

        best_i = neighbours[0]
        # Mutual pairs were already emitted from the original side; skip them.
        mutual = bool(row_idx[best_i]) and row_idx[best_i][0] == j
        if mutual:
            continue

        cands = _collect_candidates(
            neighbours, col_sc[j], residual_original, floor,
            lambda oci: _record_pair(oci, rc),
        )
        result.select_packages.append(
            LLMPackage(f"R{rc.index}", KIND_SELECT,
                       rc.doc_id, rc.index, rc.text, cands)
        )

    # --- Boundary guard: count + flagged pair ids (decision #10) --------------
    flagged = [
        list(key)
        for key, (ta, tb) in candidate_pairs.items()
        if is_boundary_suspect(ta, tb, config)
    ]
    flagged.sort()  # deterministic ordering
    result.boundary_suspect_count = len(flagged)
    result.boundary_suspect_pairs = flagged

    # --- Stable, deterministic ordering of the emitted lists ------------------
    result.verify_packages.sort(key=lambda p: (p.source_doc_id, p.source_index))
    result.select_packages.sort(key=lambda p: (p.source_doc_id, p.source_index))
    result.removed.sort(key=lambda v: v.index)
    result.added.sort(key=lambda v: v.index)

    return result


