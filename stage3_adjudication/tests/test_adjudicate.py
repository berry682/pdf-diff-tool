"""Tests for stage3_adjudication.adjudicate — signature/cache, verdict->Change mapping, loop."""

from __future__ import annotations

from stage2_scoring.types import Candidate
from stage3_adjudication.adjudicate import (
    VerdictCache,
    adjudicate_package,
    adjudicate_packages,
    package_signature,
    resolve_package,
)
from stage3_adjudication.config import Stage3Config
from stage3_adjudication.tests.conftest import (
    FakeChatClient,
    make_scoring_result,
    make_select_package,
    make_verify_package,
)
from stage3_adjudication.types import (
    LABEL_ADDED,
    LABEL_CHANGED,
    LABEL_REMOVED,
    LABEL_UNCHANGED,
)


# ---------------------------------------------------------------------------
# package_signature
# ---------------------------------------------------------------------------

class TestSignature:
    def test_independent_of_indices_and_ids(self) -> None:
        a = make_verify_package("O1", source_index=1, cand_index=1)
        b = make_verify_package("O99", source_index=42, cand_index=7)
        # Same texts/kind/allow_none -> same signature despite different ids/indices.
        assert package_signature(a, "v1") == package_signature(b, "v1")

    def test_changes_with_text(self) -> None:
        a = make_verify_package(source_text="one")
        b = make_verify_package(source_text="two")
        assert package_signature(a, "v1") != package_signature(b, "v1")

    def test_changes_with_prompt_version(self) -> None:
        a = make_verify_package()
        assert package_signature(a, "v1") != package_signature(a, "v2")


# ---------------------------------------------------------------------------
# VerdictCache
# ---------------------------------------------------------------------------

class TestVerdictCache:
    def test_put_get_roundtrip(self, tmp_path) -> None:
        cache = VerdictCache(tmp_path, "some/model:tag")
        cache.put("sig1", {"is_match": True, "reason": "café"})
        assert cache.get("sig1") == {"is_match": True, "reason": "café"}

    def test_miss_returns_none(self, tmp_path) -> None:
        assert VerdictCache(tmp_path, "m").get("absent") is None

    def test_corrupt_file_is_a_miss(self, tmp_path) -> None:
        cache = VerdictCache(tmp_path, "m")
        cache.put("sig", {"a": 1})
        # Corrupt the stored file.
        f = next((tmp_path / "m").glob("*.json"))
        f.write_text("{not json", encoding="utf-8")
        assert cache.get("sig") is None


# ---------------------------------------------------------------------------
# resolve_package — verdict -> Change records
# ---------------------------------------------------------------------------

class TestResolveVerify:
    def test_match_changed_makes_changed_pair(self) -> None:
        pkg = make_verify_package(source_index=3, cand_index=4,
                                  source_text="S", cand_text="C", cosine=0.9)
        verdict = {"is_match": True, "meaning_changed": True, "reason": "value differs"}
        [c] = resolve_package(pkg, verdict, "orig")
        assert c.label == LABEL_CHANGED
        assert (c.original_index, c.revision_index) == (3, 4)
        assert (c.original_text, c.revision_text) == ("S", "C")
        assert c.cosine == 0.9
        assert c.reason == "value differs"
        assert c.package_id == "O1"

    def test_match_unchanged_makes_unchanged_pair(self) -> None:
        pkg = make_verify_package()
        verdict = {"is_match": True, "meaning_changed": False, "reason": "just wording"}
        [c] = resolve_package(pkg, verdict, "orig")
        assert c.label == LABEL_UNCHANGED

    def test_not_a_match_splits_into_removed_and_added(self) -> None:
        pkg = make_verify_package(source_index=3, cand_index=4,
                                  source_text="S", cand_text="C")
        verdict = {"is_match": False, "meaning_changed": False, "reason": "different"}
        changes = resolve_package(pkg, verdict, "orig")
        by_label = {c.label: c for c in changes}
        assert set(by_label) == {LABEL_REMOVED, LABEL_ADDED}
        assert by_label[LABEL_REMOVED].original_index == 3
        assert by_label[LABEL_REMOVED].revision_index is None
        assert by_label[LABEL_ADDED].revision_index == 4
        assert by_label[LABEL_ADDED].original_index is None


class TestResolveSelect:
    def test_choice_picks_candidate(self) -> None:
        pkg = make_select_package(source_index=2, candidates=[
            Candidate("rev", 5, "first", cosine=0.72, rank=1),
            Candidate("rev", 6, "second", cosine=0.66, rank=2),
        ])
        verdict = {"choice": 2, "meaning_changed": True, "reason": "picked 2"}
        [c] = resolve_package(pkg, verdict, "orig")
        assert c.label == LABEL_CHANGED
        assert (c.original_index, c.revision_index) == (2, 6)

    def test_choice_zero_orphans_original_source(self) -> None:
        pkg = make_select_package(source_doc_id="orig", source_index=2)
        verdict = {"choice": 0, "meaning_changed": False, "reason": "none fit"}
        [c] = resolve_package(pkg, verdict, "orig")
        assert c.label == LABEL_REMOVED
        assert c.original_index == 2

    def test_choice_zero_orphans_revision_source_as_added(self) -> None:
        pkg = make_select_package(source_doc_id="rev", source_index=7, candidates=[
            Candidate("orig", 1, "o1", cosine=0.7, rank=1),
        ])
        verdict = {"choice": 0, "meaning_changed": False, "reason": "none"}
        [c] = resolve_package(pkg, verdict, "orig")
        assert c.label == LABEL_ADDED
        assert c.revision_index == 7

    def test_out_of_range_choice_treated_as_none(self) -> None:
        pkg = make_select_package(source_doc_id="orig", source_index=2, candidates=[
            Candidate("rev", 5, "only", cosine=0.7, rank=1),
        ])
        [c] = resolve_package(pkg, {"choice": 9, "meaning_changed": False,
                                    "reason": "?"}, "orig")
        assert c.label == LABEL_REMOVED


# ---------------------------------------------------------------------------
# adjudicate_package — cache-first
# ---------------------------------------------------------------------------

class TestAdjudicatePackage:
    def test_cache_hit_skips_client(self, tmp_path) -> None:
        pkg = make_verify_package()
        cfg = Stage3Config(verdict_cache_dir=str(tmp_path))
        cache = VerdictCache(tmp_path, cfg.llm_model)
        cache.put(package_signature(pkg, cfg.prompt_version),
                  {"is_match": True, "meaning_changed": False, "reason": "cached"})

        client = FakeChatClient()  # no queued verdicts -> would raise if called
        verdict, from_cache = adjudicate_package(pkg, client, cfg, cache)
        assert from_cache is True
        assert verdict["reason"] == "cached"
        assert client.calls == []

    def test_miss_calls_and_writes_cache(self, tmp_path) -> None:
        pkg = make_verify_package()
        cfg = Stage3Config(verdict_cache_dir=str(tmp_path))
        cache = VerdictCache(tmp_path, cfg.llm_model)
        client = FakeChatClient([{"is_match": True, "meaning_changed": True,
                                  "reason": "fresh"}])
        verdict, from_cache = adjudicate_package(pkg, client, cfg, cache)
        assert from_cache is False
        assert len(client.calls) == 1
        # Written through: a second lookup is now a hit.
        assert cache.get(package_signature(pkg, cfg.prompt_version))["reason"] == "fresh"


# ---------------------------------------------------------------------------
# adjudicate_packages — the whole loop
# ---------------------------------------------------------------------------

class TestAdjudicatePackages:
    def test_resolves_every_package_in_id_order(self) -> None:
        scoring = make_scoring_result(
            verify=[make_verify_package("O5", source_index=5, cand_index=5)],
            select=[make_select_package("O2", source_index=2)],
        )
        cfg = Stage3Config(verdict_cache_dir=None)
        client = FakeChatClient([
            {"choice": 1, "meaning_changed": True, "reason": "s"},   # O2 (sorted first)
            {"is_match": True, "meaning_changed": True, "reason": "v"},  # O5
        ])
        changes, verdicts = adjudicate_packages(scoring, client, cfg)

        assert [v.package_id for v in verdicts] == ["O2", "O5"]  # id order
        assert all(v.from_cache is False for v in verdicts)
        assert all(v.final_labels for v in verdicts)
        assert len(changes) == 2

    def test_prompt_version_mismatch_raises(self) -> None:
        scoring = make_scoring_result(verify=[make_verify_package()])
        cfg = Stage3Config(prompt_version="v-does-not-exist", verdict_cache_dir=None)
        try:
            adjudicate_packages(scoring, FakeChatClient(), cfg)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError("expected ValueError on prompt-version mismatch")
