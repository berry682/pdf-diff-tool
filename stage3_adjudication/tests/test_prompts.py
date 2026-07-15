"""Tests for stage3_adjudication.prompts — message/schema construction and dispatch."""

from __future__ import annotations

import pytest

from stage2_scoring.types import KIND_SELECT, KIND_VERIFY, Candidate, LLMPackage
from stage3_adjudication.prompts import PROMPT_VERSION, VERIFY_SCHEMA, build_messages, select_schema
from stage3_adjudication.tests.conftest import make_select_package, make_verify_package


def test_prompt_version_is_v1() -> None:
    assert PROMPT_VERSION == "v1"


class TestVerify:
    def test_shape_and_texts(self) -> None:
        pkg = make_verify_package(source_text="THE SOURCE", cand_text="THE CANDIDATE")
        messages, schema, name = build_messages(pkg)

        assert [m["role"] for m in messages] == ["system", "user"]
        assert name == "verify_verdict"
        assert schema is VERIFY_SCHEMA
        user = messages[1]["content"]
        assert "THE SOURCE" in user and "THE CANDIDATE" in user
        # The schema demands exactly the three verdict fields.
        assert set(schema["required"]) == {"is_match", "meaning_changed", "reason"}

    def test_requires_exactly_one_candidate(self) -> None:
        bad = LLMPackage("O9", KIND_VERIFY, "orig", 9, "s", [])
        with pytest.raises(ValueError):
            build_messages(bad)


class TestSelect:
    def test_choice_bounded_to_candidate_count(self) -> None:
        pkg = make_select_package(candidates=[
            Candidate("rev", 1, "cand A", cosine=0.7, rank=1),
            Candidate("rev", 2, "cand B", cosine=0.66, rank=2),
            Candidate("rev", 3, "cand C", cosine=0.62, rank=3),
        ])
        messages, schema, name = build_messages(pkg)
        assert name == "select_verdict"
        assert schema["properties"]["choice"]["maximum"] == 3
        assert schema["properties"]["choice"]["minimum"] == 0
        user = messages[1]["content"]
        for text in ("cand A", "cand B", "cand C"):
            assert text in user

    def test_schema_helper_bounds(self) -> None:
        assert select_schema(4)["properties"]["choice"]["maximum"] == 4

    def test_empty_candidates_raises(self) -> None:
        bad = LLMPackage("O8", KIND_SELECT, "orig", 8, "s", [])
        with pytest.raises(ValueError):
            build_messages(bad)


def test_unknown_kind_raises() -> None:
    bad = LLMPackage("X1", "mystery", "orig", 1, "s",
                     [Candidate("rev", 1, "c", cosine=0.5, rank=1)])
    with pytest.raises(ValueError):
        build_messages(bad)
