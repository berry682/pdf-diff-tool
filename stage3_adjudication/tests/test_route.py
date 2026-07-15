"""Tests for stage3_adjudication.route — carry-over, reconciliation, stats, JSON round-trip."""

from __future__ import annotations

from stage2_scoring.types import MatchPair, Verdict
from stage2_scoring.types import LABEL_UNCHANGED as S_UNCHANGED
from stage2_scoring.types import LABEL_ADDED as S_ADDED
from stage2_scoring.types import LABEL_REMOVED as S_REMOVED
from stage3_adjudication.config import Stage3Config
from stage3_adjudication.route import build_result, read_result, result_filename, write_result
from stage3_adjudication.tests.conftest import make_scoring_result
from stage3_adjudication.types import (
    LABEL_ADDED,
    LABEL_CHANGED,
    LABEL_REMOVED,
    LABEL_UNCHANGED,
    SOURCE_HASH,
    SOURCE_LLM,
    SOURCE_SCORING,
    AdjudicationResult,
    Change,
    PackageVerdict,
)

FIXED_TS = "2026-07-02T00:00:00+00:00"


class TestCarryOver:
    def test_stage2_finals_become_changes(self) -> None:
        scoring = make_scoring_result(
            unchanged=[MatchPair(0, 0, S_UNCHANGED, content_hash="h" * 64)],
            removed=[Verdict("orig", 5, S_REMOVED, "gone text")],
            added=[Verdict("rev", 7, S_ADDED, "new text")],
        )
        r = build_result(scoring, [], [], Stage3Config(), created_at=FIXED_TS)

        assert len(r.unchanged) == 1
        assert r.unchanged[0].source == SOURCE_HASH
        assert (r.unchanged[0].original_index, r.unchanged[0].revision_index) == (0, 0)
        assert r.removed[0].source == SOURCE_SCORING
        assert r.removed[0].original_index == 5 and r.removed[0].original_text == "gone text"
        assert r.added[0].source == SOURCE_SCORING
        assert r.added[0].revision_index == 7


class TestReconcile:
    def test_matched_pair_suppresses_orphan_of_same_chunk(self) -> None:
        # An LLM pair claims rev index 4; a separate LLM orphan also claims rev 4.
        pair = Change(LABEL_CHANGED, SOURCE_LLM, original_index=1, revision_index=4,
                      package_id="O1")
        orphan = Change(LABEL_ADDED, SOURCE_LLM, revision_index=4, package_id="O2")
        r = build_result(make_scoring_result(), [pair, orphan], [],
                         Stage3Config(), created_at=FIXED_TS)
        assert len(r.changed) == 1
        assert r.added == []                       # orphan dropped
        assert r.stats["reconciled_conflicts"] == 1

    def test_conflicting_pair_demotes_free_side_not_dropped(self) -> None:
        # Two LLM pairs both claim orig 1. The loser must NOT vanish: its free
        # revision side (rev 2) is demoted to 'added' so the chunk still appears.
        a = Change(LABEL_CHANGED, SOURCE_LLM, original_index=1, revision_index=1,
                   revision_text="rev one", package_id="O1")
        b = Change(LABEL_CHANGED, SOURCE_LLM, original_index=1, revision_index=2,
                   revision_text="rev two", package_id="R2")
        r = build_result(make_scoring_result(), [a, b], [], Stage3Config(),
                         created_at=FIXED_TS)
        assert len(r.changed) == 1                          # a kept as the pair
        assert [c.revision_index for c in r.added] == [2]   # b demoted, not dropped
        assert r.added[0].revision_text == "rev two"
        assert r.stats["reconciled_conflicts"] == 1

    def test_stronger_pair_wins_over_weaker_regardless_of_index(self) -> None:
        # Two LLM pairs both claim rev 21. The weaker one (lower cosine) has the
        # LOWER original index, so an index-only tiebreak would wrongly keep it.
        # Confidence must win: the stronger pair is kept, the weaker is demoted.
        weak = Change(LABEL_UNCHANGED, SOURCE_LLM, original_index=20, revision_index=21,
                      original_text="weak src", cosine=0.687, package_id="O20")
        strong = Change(LABEL_CHANGED, SOURCE_LLM, original_index=19, revision_index=21,
                        cosine=0.957, package_id="O19")
        r = build_result(make_scoring_result(), [weak, strong], [], Stage3Config(),
                         created_at=FIXED_TS)
        assert [c.original_index for c in r.changed] == [19]   # strong pair kept
        assert r.unchanged == []                               # weak pair not kept as-is
        assert [c.original_index for c in r.removed] == [20]   # weak's free side demoted
        assert r.stats["reconciled_conflicts"] == 1

    def test_duplicate_pairs_deduped(self) -> None:
        a = Change(LABEL_CHANGED, SOURCE_LLM, original_index=1, revision_index=1,
                   package_id="O1")
        b = Change(LABEL_UNCHANGED, SOURCE_LLM, original_index=1, revision_index=1,
                   package_id="R1")
        r = build_result(make_scoring_result(), [a, b], [], Stage3Config(),
                         created_at=FIXED_TS)
        # Only one of the two survives (both claim orig1/rev1).
        assert len(r.changed) + len(r.unchanged) == 1
        assert r.stats["reconciled_conflicts"] == 1

    def test_hash_unchanged_never_dropped(self) -> None:
        scoring = make_scoring_result(
            unchanged=[MatchPair(2, 2, S_UNCHANGED, content_hash="h" * 64)],
        )
        # A stray LLM orphan tries to claim orig 2 — the hash pair must win.
        orphan = Change(LABEL_REMOVED, SOURCE_LLM, original_index=2, package_id="O2")
        r = build_result(scoring, [orphan], [], Stage3Config(), created_at=FIXED_TS)
        assert len(r.unchanged) == 1
        assert r.removed == []


class TestStatsAndAssembly:
    def test_stats_counts(self) -> None:
        verdicts = [
            PackageVerdict("O1", "verify", {}, [LABEL_CHANGED], from_cache=False),
            PackageVerdict("R2", "select", {}, [LABEL_REMOVED], from_cache=True),
        ]
        changes = [
            Change(LABEL_CHANGED, SOURCE_LLM, original_index=1, revision_index=1),
            Change(LABEL_REMOVED, SOURCE_LLM, original_index=9),
        ]
        r = build_result(make_scoring_result(), changes, verdicts, Stage3Config(),
                         created_at=FIXED_TS)
        assert r.stats["changed"] == 1
        assert r.stats["removed"] == 1
        assert r.stats["packages_adjudicated"] == 2
        assert r.stats["verify_packages"] == 1
        assert r.stats["select_packages"] == 1
        assert r.stats["verdicts_from_cache"] == 1


class TestRoundTrip:
    def test_filename(self) -> None:
        assert result_filename("orig", "rev") == "orig__rev.diff.json"

    def test_write_then_read_equals(self, tmp_path) -> None:
        verdicts = [PackageVerdict("O1", "verify",
                                   {"is_match": True, "meaning_changed": True,
                                    "reason": "café"},
                                   [LABEL_CHANGED], from_cache=False)]
        changes = [Change(LABEL_CHANGED, SOURCE_LLM, original_index=1, revision_index=1,
                          original_text="a", revision_text="b", cosine=0.8,
                          package_id="O1", reason="café")]
        r = build_result(make_scoring_result(), changes, verdicts, Stage3Config(),
                         created_at=FIXED_TS)
        path = write_result(r, tmp_path)
        assert path == tmp_path / "orig__rev.diff.json"
        loaded = read_result(path)
        assert loaded == r
        assert isinstance(loaded, AdjudicationResult)
        assert isinstance(loaded.changed[0], Change)
        assert isinstance(loaded.verdicts[0], PackageVerdict)
