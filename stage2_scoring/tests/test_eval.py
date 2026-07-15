"""Tests for the Stage-2 eval harness (synth + evaluate)."""

from __future__ import annotations

from stage2_scoring.eval.evaluate import compute_metrics, evaluate
from stage2_scoring.eval.synth import (
    GroundTruth,
    SynthConfig,
    build_original,
    synthesize_revision,
)
from stage2_scoring.types import (
    KIND_VERIFY,
    LABEL_ADDED,
    LABEL_REMOVED,
    LABEL_UNCHANGED,
    Candidate,
    LLMPackage,
    MatchPair,
    ScoringResult,
    Verdict,
)


# ---------------------------------------------------------------------------
# synth.py
# ---------------------------------------------------------------------------

class TestSynthesize:
    _CFG = SynthConfig(n_insert=3, n_delete=2, n_modify=4, n_move=2, seed=7)

    def test_ground_truth_counts_match_config(self) -> None:
        original = build_original(20, seed=1)
        revision, gt = synthesize_revision(original, "rev", config=self._CFG)
        assert len(gt.added) == 3
        assert len(gt.removed) == 2
        assert len(gt.changed_pairs) == 4
        # The rest of the originals survive unchanged.
        assert len(gt.unchanged_pairs) == 20 - 2 - 4
        # Revision length = survivors (unchanged + changed) + inserts.
        assert len(revision) == (20 - 2) + 3

    def test_revision_indices_are_contiguous(self) -> None:
        original = build_original(20, seed=1)
        revision, _ = synthesize_revision(original, "rev", config=self._CFG)
        assert [c.index for c in revision] == list(range(len(revision)))

    def test_unchanged_chunks_keep_their_hash(self) -> None:
        original = build_original(20, seed=1)
        revision, gt = synthesize_revision(original, "rev", config=self._CFG)
        orig_hash = {c.index: c.content_hash for c in original}
        rev_hash = {c.index: c.content_hash for c in revision}
        # Each unchanged pair must share an identical content hash...
        for oi, ri in gt.unchanged_pairs:
            assert rev_hash[ri] == orig_hash[oi]
        # ...and each changed pair must NOT (the edit altered the text).
        for oi, ri in gt.changed_pairs:
            assert rev_hash[ri] != orig_hash[oi]

    def test_deterministic(self) -> None:
        original = build_original(20, seed=1)
        r1, g1 = synthesize_revision(original, "rev", config=self._CFG)
        r2, g2 = synthesize_revision(original, "rev", config=self._CFG)
        assert [c.text for c in r1] == [c.text for c in r2]
        assert g1 == g2

    def test_rejects_overconsuming_originals(self) -> None:
        original = build_original(5, seed=1)
        bad = SynthConfig(n_delete=3, n_modify=4)  # 7 > 5
        try:
            synthesize_revision(original, "rev", config=bad)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError("expected ValueError")


# ---------------------------------------------------------------------------
# evaluate.compute_metrics (pure scoring, no pipeline run)
# ---------------------------------------------------------------------------

def _result(**buckets) -> ScoringResult:
    r = ScoringResult.empty("orig", "rev", config={}, created_at="t")
    for k, v in buckets.items():
        setattr(r, k, v)
    return r


class TestComputeMetrics:
    # Truth: one unchanged, one changed, one added, one removed.
    GT = GroundTruth(
        unchanged_pairs=[(0, 0)],
        changed_pairs=[(1, 1)],
        added=[2],
        removed=[2],
    )

    def test_perfect_prediction(self) -> None:
        # The changed pair (1,1) now surfaces as a verify package (source +
        # single candidate), which the evaluator counts as "changed" on both sides.
        result = _result(
            unchanged=[MatchPair(0, 0, LABEL_UNCHANGED, content_hash="h")],
            verify_packages=[
                LLMPackage(
                    "O1", KIND_VERIFY, "orig", 1, "changed source",
                    [Candidate("rev", 1, "changed candidate", cosine=0.9,
                               rank=1, lexical=0.95)],
                )
            ],
            added=[Verdict("rev", 2, LABEL_ADDED)],
            removed=[Verdict("orig", 2, LABEL_REMOVED)],
        )
        rep = compute_metrics(result, self.GT, n_original=3, n_revision=3)
        for cat in ("unchanged", "added", "removed", "changed"):
            assert rep.metrics[cat].precision == 1.0
            assert rep.metrics[cat].recall == 1.0
        assert rep.changes_misbucketed_as_addremove == 0

    def test_change_misbucketed_as_orphans(self) -> None:
        # Floor too high: the changed pair was orphaned on both sides.
        result = _result(
            unchanged=[MatchPair(0, 0, LABEL_UNCHANGED, content_hash="h")],
            added=[Verdict("rev", 1, LABEL_ADDED), Verdict("rev", 2, LABEL_ADDED)],
            removed=[Verdict("orig", 1, LABEL_REMOVED), Verdict("orig", 2, LABEL_REMOVED)],
        )
        rep = compute_metrics(result, self.GT, n_original=3, n_revision=3)
        # Both the original and revision side of the change were mis-bucketed.
        assert rep.changes_misbucketed_as_addremove == 2
        assert rep.metrics["changed"].recall == 0.0
        # Those orphan predictions are also false positives for add/remove.
        assert rep.metrics["added"].fp == 1
        assert rep.metrics["removed"].fp == 1


# ---------------------------------------------------------------------------
# evaluate end-to-end (full pipeline via the live embedder)
# ---------------------------------------------------------------------------

class TestEvaluateEndToEnd:
    def test_runs_and_scores_unchanged_perfectly(self, live_config, live_embedder) -> None:
        # Hash matching is embedder-independent, so the unchanged bucket is exact
        # regardless of the embedding model — that is the invariant under test.
        # (We do NOT assert removed-recall == 1.0 here: that only held for the old
        # hash stub, whose near-orthogonal vectors left every deleted chunk an
        # orphan.  The real model legitimately pairs some random-word survivors.)
        original = build_original(16, seed=3)
        revision, gt = synthesize_revision(
            original, "rev", config=SynthConfig(seed=3)
        )
        rep = evaluate(
            original, revision, gt,
            config=live_config(),
            embedder=live_embedder,
        )
        assert rep.embedder_name == "ApiEmbedder"
        assert rep.n_original == 16
        assert rep.n_revision == 17
        # Every truly-unchanged chunk is recovered by exact hash match, with no
        # false positives — hash matching never depends on the cosine model.
        assert rep.metrics["unchanged"].recall == 1.0
        assert rep.metrics["unchanged"].precision == 1.0
