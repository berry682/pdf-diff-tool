"""Round-trip tests for the Stage-2 dataclasses.

Each type must survive ``obj -> to_dict -> json.dumps -> json.loads ->
from_dict`` and compare field-for-field equal to the original.  JSON is dumped
with the same options the store uses (``sort_keys``, ``ensure_ascii=False``) to
catch any non-serializable field early.
"""

from __future__ import annotations

import json

from stage2_scoring.config import SCORING_VERSION, STAGE_NAME, ScoringConfig
from stage2_scoring.types import (
    KIND_SELECT,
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
import dataclasses


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _roundtrip_json(payload: dict) -> dict:
    """Dump to JSON the way the store does, then parse back."""
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return json.loads(text)


def _sample_candidate(idx: int = 3, lexical: float | None = None) -> Candidate:
    return Candidate(
        doc_id="rev",
        index=idx,
        text="A candidate paragraph with unicode: café.",
        cosine=0.812345,
        rank=1,
        lexical=lexical,
    )


def _sample_result() -> ScoringResult:
    cfg = ScoringConfig()
    result = ScoringResult.empty(
        original_doc_id="orig",
        revision_doc_id="rev",
        config=dataclasses.asdict(cfg),
        created_at="2026-06-17T12:00:00Z",
    )
    result.unchanged.append(
        MatchPair(0, 0, label=LABEL_UNCHANGED, content_hash="a" * 64)
    )
    result.added.append(Verdict("rev", 9, label=LABEL_ADDED, text="brand new line"))
    result.removed.append(Verdict("orig", 4, label=LABEL_REMOVED, text="deleted line"))
    result.verify_packages.append(
        LLMPackage(
            package_id="O2",
            kind=KIND_VERIFY,
            source_doc_id="orig",
            source_index=2,
            source_text="source text",
            candidates=[_sample_candidate(2, lexical=0.7)],
        )
    )
    result.select_packages.append(
        LLMPackage(
            package_id="O3",
            kind=KIND_SELECT,
            source_doc_id="orig",
            source_index=3,
            source_text="ambiguous source",
            candidates=[_sample_candidate(5), _sample_candidate(6)],
        )
    )
    result.boundary_suspect_count = 1
    result.boundary_suspect_pairs = [[2, 2]]
    result.stats = {"residual_original": 4, "residual_revision": 5}
    return result


# ---------------------------------------------------------------------------
# Per-type round trips
# ---------------------------------------------------------------------------

class TestCandidateRoundTrip:
    def test_with_lexical_none(self) -> None:
        c = _sample_candidate(lexical=None)
        assert Candidate.from_dict(_roundtrip_json(c.to_dict())) == c

    def test_with_lexical_value(self) -> None:
        c = _sample_candidate(lexical=0.55)
        assert Candidate.from_dict(_roundtrip_json(c.to_dict())) == c


class TestLLMPackageRoundTrip:
    def test_verify(self) -> None:
        pkg = LLMPackage(
            package_id="O1",
            kind=KIND_VERIFY,
            source_doc_id="orig",
            source_index=1,
            source_text="s",
            candidates=[_sample_candidate()],
        )
        assert LLMPackage.from_dict(_roundtrip_json(pkg.to_dict())) == pkg

    def test_select_multi_candidate(self) -> None:
        pkg = LLMPackage(
            package_id="O2",
            kind=KIND_SELECT,
            source_doc_id="orig",
            source_index=2,
            source_text="s",
            candidates=[_sample_candidate(4), _sample_candidate(5)],
        )
        assert LLMPackage.from_dict(_roundtrip_json(pkg.to_dict())) == pkg

    def test_candidates_remain_dataclasses(self) -> None:
        pkg = LLMPackage("O3", KIND_SELECT, "orig", 3, "s", [_sample_candidate()])
        restored = LLMPackage.from_dict(_roundtrip_json(pkg.to_dict()))
        assert all(isinstance(c, Candidate) for c in restored.candidates)

    def test_allow_none_defaults_true(self) -> None:
        pkg = LLMPackage("O4", KIND_VERIFY, "orig", 4, "s")
        assert pkg.allow_none is True


class TestMatchPairRoundTrip:
    def test_unchanged_exact_hash(self) -> None:
        mp = MatchPair(0, 0, label=LABEL_UNCHANGED, content_hash="b" * 64)
        assert MatchPair.from_dict(_roundtrip_json(mp.to_dict())) == mp

    def test_optional_scores_round_trip(self) -> None:
        # The optional cosine/lexical fields still round-trip when populated.
        mp = MatchPair(1, 2, label=LABEL_UNCHANGED, cosine=0.96, lexical=0.91)
        assert MatchPair.from_dict(_roundtrip_json(mp.to_dict())) == mp


class TestVerdictRoundTrip:
    def test_added(self) -> None:
        v = Verdict("rev", 7, label=LABEL_ADDED, text="new")
        assert Verdict.from_dict(_roundtrip_json(v.to_dict())) == v

    def test_removed(self) -> None:
        v = Verdict("orig", 8, label=LABEL_REMOVED, text="gone")
        assert Verdict.from_dict(_roundtrip_json(v.to_dict())) == v


class TestScoringResultRoundTrip:
    def test_full_result_equal(self) -> None:
        result = _sample_result()
        restored = ScoringResult.from_dict(_roundtrip_json(result.to_dict()))
        assert restored == result

    def test_nested_types_preserved(self) -> None:
        restored = ScoringResult.from_dict(_roundtrip_json(_sample_result().to_dict()))
        assert isinstance(restored.unchanged[0], MatchPair)
        assert isinstance(restored.added[0], Verdict)
        assert isinstance(restored.verify_packages[0], LLMPackage)
        assert isinstance(restored.verify_packages[0].candidates[0], Candidate)

    def test_boundary_pairs_are_lists(self) -> None:
        restored = ScoringResult.from_dict(_roundtrip_json(_sample_result().to_dict()))
        assert restored.boundary_suspect_pairs == [[2, 2]]

    def test_manifest_header(self) -> None:
        restored = ScoringResult.from_dict(_roundtrip_json(_sample_result().to_dict()))
        assert restored.version == SCORING_VERSION
        assert restored.stage == STAGE_NAME

    def test_empty_result_round_trips(self) -> None:
        empty = ScoringResult.empty("orig", "rev", dataclasses.asdict(ScoringConfig()), "2026-06-17T00:00:00Z")
        restored = ScoringResult.from_dict(_roundtrip_json(empty.to_dict()))
        assert restored == empty
