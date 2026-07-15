"""Tests for stage2_scoring.pairing — every classification branch on small inputs.

The similarity top-k is hand-built so each scenario deterministically lands on a
single branch.  ``pair_residuals`` reads only the top-k indices/scores (not the
matrix), so the matrix is a correctly-shaped zero array.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from stage1_ingestion.models import Chunk
from stage2_scoring.config import ScoringConfig
from stage2_scoring.pairing import is_boundary_suspect, pair_residuals
from stage2_scoring.similarity import SimilarityResult, TopK
from stage2_scoring.types import (
    KIND_SELECT,
    KIND_VERIFY,
    LABEL_ADDED,
    LABEL_REMOVED,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _chunk(doc_id: str, index: int, text: str) -> Chunk:
    return Chunk(
        doc_id=doc_id,
        index=index,
        text=text,
        section_path=(),
        page_no=0,
        char_start=0,
        char_end=len(text),
        content_hash="z" * 64,
    )


def _sim(row_idx, row_sc, col_idx, col_sc, n_o, n_r) -> SimilarityResult:
    return SimilarityResult(
        matrix=np.zeros((n_o, n_r), dtype=np.float32),
        row_topk=TopK(indices=row_idx, scores=row_sc),
        col_topk=TopK(indices=col_idx, scores=col_sc),
    )


# ---------------------------------------------------------------------------
# Mutual best, at/above floor -> verify package (never auto-labeled)
# ---------------------------------------------------------------------------

class TestVerify:
    def test_clean_mutual_pair_to_verify(self) -> None:
        o = [_chunk("orig", 0, "The system shall log all access events.")]
        r = [_chunk("rev", 0, "The system shall record all access attempts to disk.")]
        sim = _sim([[0]], [[0.85]], [[0]], [[0.85]], 1, 1)
        res = pair_residuals(o, r, sim, ScoringConfig())

        assert len(res.verify_packages) == 1
        pkg = res.verify_packages[0]
        assert pkg.kind == KIND_VERIFY
        assert pkg.source_index == 0 and pkg.source_doc_id == "orig"
        assert len(pkg.candidates) == 1
        assert pkg.candidates[0].index == 0
        assert pkg.candidates[0].cosine == 0.85
        assert pkg.candidates[0].lexical is not None  # carried as a hint for Stage 3
        assert pkg.allow_none is True
        # nothing else fired
        assert res.select_packages == []
        assert res.added == [] and res.removed == []
        # these realistic texts do not trip the boundary guard
        assert res.boundary_suspect_count == 0

    def test_near_identical_mutual_pair_still_defers_to_verify(self) -> None:
        # Even a one-token edit (very high cosine + lexical) is no longer
        # auto-labeled: every non-exact match goes to the LLM as a verify package.
        base = " ".join(f"w{i}" for i in range(40))
        edited = base.replace("w20", "W20")  # one of 40 tokens changed
        o = [_chunk("orig", 0, base)]
        r = [_chunk("rev", 0, edited)]
        sim = _sim([[0]], [[0.995]], [[0]], [[0.995]], 1, 1)
        res = pair_residuals(o, r, sim, ScoringConfig())

        assert len(res.verify_packages) == 1
        pkg = res.verify_packages[0]
        assert (pkg.source_index, pkg.candidates[0].index) == (0, 0)
        assert pkg.candidates[0].cosine == 0.995
        assert pkg.candidates[0].lexical >= 0.97  # trivial edit, but still deferred
        assert res.select_packages == []


# ---------------------------------------------------------------------------
# Near-mutual (above floor, not mutual rank-1) -> select package
# ---------------------------------------------------------------------------

class TestSelect:
    def test_near_mutual_to_select(self) -> None:
        # o0 and o1 both point at r0; r0 points back at o1 -> o0 is near-mutual.
        o = [_chunk("orig", 0, "First original paragraph about logging."),
             _chunk("orig", 1, "Second original paragraph about logging events.")]
        r = [_chunk("rev", 0, "Revision paragraph about logging events here.")]
        sim = _sim(
            row_idx=[[0], [0]], row_sc=[[0.80], [0.90]],
            col_idx=[[1, 0]], col_sc=[[0.90, 0.80]],
            n_o=2, n_r=1,
        )
        res = pair_residuals(o, r, sim, ScoringConfig())

        # o0 -> select (candidate r0); o1 -> verify (mutual with r0)
        selects = [p for p in res.select_packages if p.source_index == 0]
        assert len(selects) == 1
        pkg = selects[0]
        assert pkg.kind == KIND_SELECT
        assert pkg.source_doc_id == "orig"
        assert [c.index for c in pkg.candidates] == [0]
        assert pkg.candidates[0].cosine == 0.80
        # o0 is not also an orphan or a verify
        assert all(v.index != 0 for v in res.removed)
        assert all(p.source_index != 0 for p in res.verify_packages)


# ---------------------------------------------------------------------------
# Below floor -> orphans (removed / added)
# ---------------------------------------------------------------------------

class TestOrphans:
    def test_below_floor_to_added_and_removed(self) -> None:
        o = [_chunk("orig", 0, "Only-in-original content here.")]
        r = [_chunk("rev", 0, "Totally different revision content.")]
        # best score each way is below the 0.6 floor
        sim = _sim([[0]], [[0.30]], [[0]], [[0.30]], 1, 1)
        res = pair_residuals(o, r, sim, ScoringConfig())

        assert len(res.removed) == 1
        assert res.removed[0].label == LABEL_REMOVED
        assert res.removed[0].doc_id == "orig" and res.removed[0].index == 0

        assert len(res.added) == 1
        assert res.added[0].label == LABEL_ADDED
        assert res.added[0].doc_id == "rev" and res.added[0].index == 0

        # no pairs/packages, so no candidate pairs to flag
        assert res.verify_packages == [] and res.select_packages == []
        assert res.boundary_suspect_count == 0

    def test_no_revision_residuals_all_removed(self) -> None:
        o = [_chunk("orig", 0, "a"), _chunk("orig", 1, "b")]
        sim = _sim([[], []], [[], []], [], [], 2, 0)
        res = pair_residuals(o, [], sim, ScoringConfig())
        assert {v.index for v in res.removed} == {0, 1}
        assert res.added == []


# ---------------------------------------------------------------------------
# Boundary suspect (decision #10) — counted, with flagged pair ids
# ---------------------------------------------------------------------------

class TestBoundarySuspect:
    def test_length_ratio_increments_counter(self) -> None:
        o = [_chunk("orig", 0, "Introduction")]
        r = [_chunk("rev", 0, "Introduction to the system architecture and "
                              "deployment model overview across regions.")]
        # mutual, above floor -> a verify candidate pair
        sim = _sim([[0]], [[0.70]], [[0]], [[0.70]], 1, 1)
        res = pair_residuals(o, r, sim, ScoringConfig())

        assert len(res.verify_packages) == 1  # the pair still becomes a package
        assert res.boundary_suspect_count == 1
        assert res.boundary_suspect_pairs == [[0, 0]]

    def test_is_boundary_suspect_unit(self) -> None:
        cfg = ScoringConfig()
        # length-ratio trip
        assert is_boundary_suspect("short", "x" * 100, cfg) is True
        # containment trip (substring, long enough)
        long = "the configuration section describes all tunable parameters"
        sub = "configuration section describes all"  # >= 16 chars, substring
        assert is_boundary_suspect(sub, long, cfg) is True
        # benign pair: similar lengths, not contained
        assert is_boundary_suspect("the cat sat on the mat",
                                   "the dog sat on the rug", cfg) is False

    def test_short_containment_not_flagged(self) -> None:
        # shorter text below containment_min_chars must not trip containment,
        # and lengths are close enough not to trip the ratio either.
        cfg = replace(ScoringConfig(), boundary_length_ratio=0.2)
        assert is_boundary_suspect("abc", "abc def", cfg) is False
