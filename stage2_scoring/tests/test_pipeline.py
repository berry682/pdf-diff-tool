"""End-to-end integration test for stage2_scoring.pipeline.score.

Runs the *whole* Stage-2 pipeline (load -> hash_match -> embed -> similarity ->
pairing -> route -> write/read) on two tiny synthetic documents, using the
**live** EmbeddingGemma server (via the ``live_config`` fixture).  No stand-in
embedder: the cosines below are the real model's.

The five sentence pairs are engineered so the real model populates every
non-``select`` bucket; ``select`` is exercised directly by ``test_pairing``.
See ``_THRESHOLDS`` for how the floor slices the real cosine matrix (measured
against EmbeddingGemma-300M with its document prompt):

    mutual-best pairs (all >> floor 0.60) -> one verify package each:
        O.idx1 manual   <-> R.idx1 manual+today   cos 0.957  lex 0.857
        O.idx3 budget   <-> R.idx3 budget+revised cos 0.946  lex 0.857
        O.idx4 safety   <-> R.idx4 safety-signed  cos 0.911  lex 0.824
    orphans (best cross-side cosine < floor 0.60):
        O.idx2 legacy   (max 0.465)  -> removed
        R.idx2 appendix (max 0.460)  -> added

Stage 2 no longer auto-labels: every mutual-best (non-exact) pair defers to the
LLM as a ``verify`` package, regardless of how trivial the edit is.  ``floor``
0.60 is the only threshold that matters here (it separates the three edits from
the two orphans).  This is a TEST threshold chosen to exercise every bucket —
not necessarily the production default in ``stage2_scoring/config.py``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from stage1_ingestion.hashing import add_hashes
from stage1_ingestion.models import Chunk, Manifest
from stage1_ingestion.store import save_document
from stage2_scoring.config import SCORING_VERSION, STAGE_NAME
from stage2_scoring.pipeline import score
from stage2_scoring.route import read_result
from stage2_scoring.types import (
    KIND_VERIFY,
    LABEL_ADDED,
    LABEL_REMOVED,
    LABEL_UNCHANGED,
)

# --- Synthetic documents ----------------------------------------------------
# index 0 is identical text on both sides -> exact hash match (unchanged) and so
# never becomes a residual / never embedded.  Indices 1..4 are the residuals
# whose real EmbeddingGemma cosines drive the rest of the classification.
_SHARED = "This document describes the overall system architecture in brief."

_ORIGINAL_TEXTS = [
    _SHARED,                                                          # 0 unchanged
    "Alpha procedures were defined in section two of the manual.",    # 1  manual
    "Legacy maintenance notes for the old server room downstairs.",   # 2  legacy
    "Budget figures for the third quarter of the fiscal year.",       # 3  budget
    "Safety inspection checklist updated by the site engineer.",      # 4  safety
]
_REVISION_TEXTS = [
    _SHARED,                                                              # 0 unchanged
    "Alpha procedures were defined in section two of the manual today.",  # 1  manual+today
    "A completely new appendix covering compliance auditing rules.",      # 2  appendix
    "Budget figures for the third quarter of the fiscal year, revised.",  # 3  budget+revised
    "Safety inspection checklist signed off by the site engineer.",       # 4  safety-signed
]

# TEST thresholds (see module docstring) — NOT the production config defaults.
_THRESHOLDS = dict(floor=0.60)
_TS = "2026-06-17T00:00:00+00:00"


def _save_doc(out_dir: Path, doc_id: str, texts: list[str]) -> None:
    """Build, hash, and persist a tiny document via the Stage-1 store."""
    chunks = [
        Chunk(
            doc_id=doc_id,
            index=i,
            text=t,
            section_path=(),
            page_no=0,
            char_start=0,
            char_end=len(t),
        )
        for i, t in enumerate(texts)
    ]
    chunks = add_hashes(chunks)  # real Stage-1 hashing (SHA-256 of text)
    manifest = Manifest(
        doc_id=doc_id,
        source_path=f"{doc_id}.pdf",
        pipeline_version="0.1.0",
        config={},
        chunk_count=len(chunks),
        created_at=_TS,
    )
    save_document(chunks, manifest, out_dir)


@pytest.fixture()
def scored(tmp_path: Path, live_config):
    """Persist both docs, run the full pipeline against the live embedder."""
    _save_doc(tmp_path, "orig", _ORIGINAL_TEXTS)
    _save_doc(tmp_path, "rev", _REVISION_TEXTS)
    cfg = live_config(**_THRESHOLDS)
    result, path = score(
        "orig", "rev",
        config=cfg,
        store_dir=tmp_path,
        out_dir=tmp_path,
        embedder=None,            # built lazily from cfg -> live ApiEmbedder
        created_at=_TS,
    )
    return result, path


# ---------------------------------------------------------------------------
# Each output bucket
# ---------------------------------------------------------------------------

class TestBuckets:
    def test_unchanged_is_the_hash_matched_pair(self, scored) -> None:
        result, _ = scored
        assert len(result.unchanged) == 1
        mp = result.unchanged[0]
        assert (mp.original_index, mp.revision_index) == (0, 0)
        assert mp.label == LABEL_UNCHANGED
        assert len(mp.content_hash) == 64          # set by hash match
        assert mp.cosine is None and mp.lexical is None

    def test_all_three_edits_become_verify_packages(self, scored) -> None:
        result, _ = scored
        # All three mutual-best edits (incl. the two trivial ones) defer to the
        # LLM now — Stage 2 auto-labels nothing but exact-hash unchanged.
        by_orig = {pkg.source_index: pkg for pkg in result.verify_packages}
        assert sorted(by_orig) == [1, 3, 4]
        expected_cos = {1: 0.957, 3: 0.946, 4: 0.911}
        for oi, exp_cos in expected_cos.items():
            pkg = by_orig[oi]
            assert pkg.kind == KIND_VERIFY
            assert pkg.package_id == f"O{oi}"
            assert (pkg.source_doc_id, pkg.source_index) == ("orig", oi)
            assert pkg.allow_none is True
            assert [(c.doc_id, c.index, c.rank) for c in pkg.candidates] == [("rev", oi, 1)]
            assert pkg.candidates[0].cosine == pytest.approx(exp_cos, abs=0.01)
            assert pkg.candidates[0].lexical is not None  # carried as a hint

    def test_no_select_packages(self, scored) -> None:
        # The near-miss orphan candidates (~0.46) sit below the floor, so nothing
        # forms a select package here; select is covered by test_pairing.
        result, _ = scored
        assert result.select_packages == []

    def test_removed_is_the_legacy_paragraph(self, scored) -> None:
        result, _ = scored
        assert [(v.doc_id, v.index, v.label) for v in result.removed] == [
            ("orig", 2, LABEL_REMOVED),
        ]

    def test_added_is_the_new_appendix(self, scored) -> None:
        result, _ = scored
        assert [(v.doc_id, v.index, v.label) for v in result.added] == [
            ("rev", 2, LABEL_ADDED),
        ]


# ---------------------------------------------------------------------------
# Header, counters, persistence
# ---------------------------------------------------------------------------

class TestResultEnvelope:
    def test_header_and_counters(self, scored) -> None:
        result, _ = scored
        assert result.version == SCORING_VERSION
        assert result.stage == STAGE_NAME
        assert result.original_doc_id == "orig"
        assert result.revision_doc_id == "rev"
        assert result.stats == {
            "hash_matched": 1,
            "residual_original": 4,
            "residual_revision": 4,
            "unchanged": 1,
            "added": 1,
            "removed": 1,
            "verify": 3,
            "select": 0,
            "boundary_suspect": result.boundary_suspect_count,
        }

    def test_written_file_round_trips(self, scored, tmp_path: Path) -> None:
        result, path = scored
        assert path == tmp_path / "orig__rev.scoring.json"
        assert path.exists()
        assert read_result(path) == result
