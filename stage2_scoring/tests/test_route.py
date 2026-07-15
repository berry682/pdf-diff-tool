"""Tests for stage2_scoring.route — assembly of the single ScoringResult + JSON I/O.

``route`` does no classification; it only folds the hash-match and pairing
outputs into one result, computes counters, and round-trips through JSON.  So the
fixtures here are hand-built upstream outputs, not a real pipeline run.
"""

from __future__ import annotations

from pathlib import Path

from stage1_ingestion.models import Chunk
from stage2_scoring.config import SCORING_VERSION, STAGE_NAME, ScoringConfig
from stage2_scoring.pairing import PairingResult
from stage2_scoring.route import build_result, read_result, result_filename, write_result
from stage2_scoring.types import (
    KIND_SELECT,
    KIND_VERIFY,
    LABEL_ADDED,
    LABEL_REMOVED,
    LABEL_UNCHANGED,
    Candidate,
    LLMPackage,
    MatchPair,
    Verdict,
)

# A fixed timestamp keeps the assembled result fully deterministic.
FIXED_TS = "2026-06-17T00:00:00+00:00"


def _chunk(doc_id: str, index: int, text: str) -> Chunk:
    return Chunk(
        doc_id=doc_id,
        index=index,
        text=text,
        section_path=(),
        page_no=0,
        char_start=0,
        char_end=len(text),
        content_hash="",
    )


def _fixtures() -> tuple[list[MatchPair], list[Chunk], list[Chunk], PairingResult]:
    """Build a small but exhaustive set of upstream outputs.

    Two unchanged hash pairs; residuals of 3 original / 4 revision chunks; and a
    pairing result exercising every bucket: 1 removed, 1 added, 1 verify package,
    1 select package, plus one boundary-suspect pair.
    """
    unchanged = [
        MatchPair(0, 0, LABEL_UNCHANGED, content_hash="a" * 64),
        MatchPair(1, 1, LABEL_UNCHANGED, content_hash="b" * 64),
    ]
    residual_original = [
        _chunk("orig", 2, "Removed-only original line."),
        _chunk("orig", 3, "Changed slightly in revision."),
        _chunk("orig", 4, "Ambiguous original paragraph."),
    ]
    residual_revision = [
        _chunk("rev", 2, "Changed slightly in the revision."),
        _chunk("rev", 3, "Added-only revision line."),
        _chunk("rev", 4, "Ambiguous revision candidate one."),
        _chunk("rev", 5, "Ambiguous revision candidate two."),
    ]

    pairing = PairingResult(
        verify_packages=[
            LLMPackage(
                "O4", KIND_VERIFY, "orig", 4, "Ambiguous original paragraph.",
                [Candidate("rev", 4, "Ambiguous revision candidate one.",
                           cosine=0.81, rank=1, lexical=0.40)],
            ),
        ],
        select_packages=[
            LLMPackage(
                "R5", KIND_SELECT, "rev", 5, "Ambiguous revision candidate two.",
                [Candidate("orig", 4, "Ambiguous original paragraph.",
                           cosine=0.72, rank=1)],
            ),
        ],
        added=[Verdict("rev", 3, LABEL_ADDED, "Added-only revision line.")],
        removed=[Verdict("orig", 2, LABEL_REMOVED, "Removed-only original line.")],
        boundary_suspect_count=1,
        boundary_suspect_pairs=[[4, 4]],
    )
    return unchanged, residual_original, residual_revision, pairing


# ---------------------------------------------------------------------------
# Assembly: buckets, header, and counters
# ---------------------------------------------------------------------------

class TestBuildResult:
    def _build(self):
        unchanged, res_o, res_r, pairing = _fixtures()
        return build_result(
            "orig", "rev", unchanged, res_o, res_r, pairing,
            ScoringConfig(), created_at=FIXED_TS,
        )

    def test_header_and_snapshot(self) -> None:
        r = self._build()
        assert r.version == SCORING_VERSION
        assert r.stage == STAGE_NAME
        assert r.original_doc_id == "orig"
        assert r.revision_doc_id == "rev"
        assert r.created_at == FIXED_TS
        # config snapshot carries the placeholder thresholds verbatim.
        assert r.config["floor"] == ScoringConfig().floor
        assert r.config["top_k"] == ScoringConfig().top_k

    def test_buckets_filled(self) -> None:
        r = self._build()
        assert [(p.original_index, p.revision_index) for p in r.unchanged] == [(0, 0), (1, 1)]
        assert [v.index for v in r.added] == [3]
        assert [v.index for v in r.removed] == [2]
        assert [p.kind for p in r.verify_packages] == [KIND_VERIFY]
        assert [p.kind for p in r.select_packages] == [KIND_SELECT]

    def test_boundary_signal_copied(self) -> None:
        r = self._build()
        assert r.boundary_suspect_count == 1
        assert r.boundary_suspect_pairs == [[4, 4]]

    def test_counters(self) -> None:
        r = self._build()
        assert r.stats == {
            "hash_matched": 2,
            "residual_original": 3,
            "residual_revision": 4,
            "unchanged": 2,
            "added": 1,
            "removed": 1,
            "verify": 1,
            "select": 1,
            "boundary_suspect": 1,
        }

    def test_counters_match_bucket_lengths(self) -> None:
        r = self._build()
        assert r.stats["unchanged"] == len(r.unchanged)
        assert r.stats["added"] == len(r.added)
        assert r.stats["removed"] == len(r.removed)
        assert r.stats["verify"] == len(r.verify_packages)
        assert r.stats["select"] == len(r.select_packages)

    def test_default_created_at_is_filled(self) -> None:
        unchanged, res_o, res_r, pairing = _fixtures()
        r = build_result("orig", "rev", unchanged, res_o, res_r, pairing,
                         ScoringConfig())  # no created_at -> defaults to now
        assert r.created_at  # non-empty ISO timestamp
        assert "T" in r.created_at


# ---------------------------------------------------------------------------
# Write / read JSON round-trip
# ---------------------------------------------------------------------------

class TestRoundTrip:
    def test_filename(self) -> None:
        assert result_filename("orig", "rev") == "orig__rev.scoring.json"

    def test_write_then_read_equals(self, tmp_path: Path) -> None:
        unchanged, res_o, res_r, pairing = _fixtures()
        r = build_result("orig", "rev", unchanged, res_o, res_r, pairing,
                         ScoringConfig(), created_at=FIXED_TS)

        path = write_result(r, tmp_path)
        assert path == tmp_path / "orig__rev.scoring.json"
        assert path.exists()

        loaded = read_result(path)
        # Whole-object equality: dataclasses compare field-by-field, and
        # from_dict rebuilds the nested dataclasses, so this proves a faithful
        # JSON round-trip of every bucket + counter.
        assert loaded == r

    def test_nested_dataclasses_reconstructed(self, tmp_path: Path) -> None:
        unchanged, res_o, res_r, pairing = _fixtures()
        r = build_result("orig", "rev", unchanged, res_o, res_r, pairing,
                         ScoringConfig(), created_at=FIXED_TS)
        loaded = read_result(write_result(r, tmp_path))

        assert isinstance(loaded.unchanged[0], MatchPair)
        assert isinstance(loaded.added[0], Verdict)
        assert isinstance(loaded.verify_packages[0], LLMPackage)
        assert isinstance(loaded.verify_packages[0].candidates[0], Candidate)
        # boundary pairs survive as lists of ints (no tuples in the JSON).
        assert loaded.boundary_suspect_pairs == [[4, 4]]
