"""End-to-end tests for Stage 3.

Two layers:

* **transport-mocked** — ``adjudicate`` reads a written Stage-2 result and resolves
  its packages through a ``FakeChatClient`` (no server), proving the wiring:
  read -> adjudicate -> merge -> write.
* **live** — the real chain: ingest the sample PDFs, score them against the live
  EmbeddingGemma server (port 8080), then adjudicate the deferred packages with the
  live Gemma server (port 8001).  This is the integration the tool exists for — it
  checks Stage 3 picks up exactly what Stage 2 left off.  Skips if either server is
  down.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from stage2_scoring.config import ApiClientConfig, ScoringConfig
from stage2_scoring.pipeline import score
from stage2_scoring.route import write_result as write_scoring_result
from stage2_scoring.types import MatchPair, Verdict
from stage2_scoring.types import LABEL_ADDED as S_ADDED
from stage2_scoring.types import LABEL_REMOVED as S_REMOVED
from stage2_scoring.types import LABEL_UNCHANGED as S_UNCHANGED
from stage3_adjudication.adjudicate import adjudicate_packages
from stage3_adjudication.config import Stage3Config
from stage3_adjudication.llm import ChatClient
from stage3_adjudication.pipeline import adjudicate
from stage3_adjudication.route import read_result
from stage3_adjudication.tests.conftest import (
    FakeChatClient,
    _reachable,
    make_scoring_result,
    make_select_package,
    make_verify_package,
)
from stage3_adjudication.types import LABEL_CHANGED, LABEL_UNCHANGED, SOURCE_HASH

EMBED_BASE_URL = "http://127.0.0.1:8080/v1"
_TS = "2026-07-02T00:00:00+00:00"


# ---------------------------------------------------------------------------
# Transport-mocked end-to-end (read -> adjudicate -> merge -> write)
# ---------------------------------------------------------------------------

class TestPipelineMocked:
    def _write_scoring(self, tmp_path: Path):
        scoring = make_scoring_result(
            unchanged=[MatchPair(0, 0, S_UNCHANGED, content_hash="h" * 64)],
            removed=[Verdict("orig", 8, S_REMOVED, "removed line")],
            added=[Verdict("rev", 9, S_ADDED, "added line")],
            verify=[make_verify_package("O1", source_index=1, cand_index=1,
                                        source_text="src", cand_text="cand")],
            select=[make_select_package("O2", source_index=2)],
        )
        # Give it a real header so stage2_scoring.route.read_result round-trips it.
        scoring.version = "0.1.0"
        scoring.stage = "scoring"
        return write_scoring_result(scoring, tmp_path)

    def test_reads_resolves_and_writes(self, tmp_path: Path) -> None:
        self._write_scoring(tmp_path)
        client = FakeChatClient([
            {"is_match": True, "meaning_changed": True, "reason": "value"},   # O1
            {"choice": 1, "meaning_changed": False, "reason": "same"},        # O2
        ])
        cfg = Stage3Config(verdict_cache_dir=None, store_dir=str(tmp_path),
                           out_dir=str(tmp_path))
        result, path = adjudicate("orig", "rev", config=cfg, client=client,
                                  store_dir=tmp_path, out_dir=tmp_path, created_at=_TS)

        # Both packages adjudicated; Stage-2 finals carried over.
        assert result.stats["packages_adjudicated"] == 2
        assert len(result.changed) == 1                 # O1 -> changed
        # O2 select chose candidate 1 with meaning unchanged -> unchanged pair.
        assert any(c.source == "llm" for c in result.unchanged)
        assert any(c.source == SOURCE_HASH for c in result.unchanged)  # hash pair kept
        assert [c.original_index for c in result.removed] == [8]
        assert [c.revision_index for c in result.added] == [9]

        assert path == tmp_path / "orig__rev.diff.json"
        assert read_result(path) == result

    def test_no_packages_needs_no_client(self, tmp_path: Path) -> None:
        scoring = make_scoring_result(
            unchanged=[MatchPair(0, 0, S_UNCHANGED, content_hash="h" * 64)],
            removed=[Verdict("orig", 2, S_REMOVED, "x")],
        )
        scoring.version, scoring.stage = "0.1.0", "scoring"
        write_scoring_result(scoring, tmp_path)
        cfg = Stage3Config(verdict_cache_dir=None)
        # client=None and no packages -> never constructs a ChatClient.
        result, _ = adjudicate("orig", "rev", config=cfg, client=None,
                               store_dir=tmp_path, out_dir=tmp_path, created_at=_TS)
        assert result.verdicts == []
        assert len(result.unchanged) == 1 and len(result.removed) == 1


# ---------------------------------------------------------------------------
# Live single-package sanity (fast: one or two real Gemma calls)
# ---------------------------------------------------------------------------

class TestLiveAdjudicator:
    def test_clear_value_change_is_changed(self, live_llm_config) -> None:
        pkg = make_verify_package(
            source_text="The system shall boot within 5 seconds.",
            cand_text="The system shall boot within 30 seconds.",
        )
        cfg = live_llm_config()
        changes, verdicts = adjudicate_packages(
            make_scoring_result(verify=[pkg]), ChatClient(cfg), cfg
        )
        assert len(changes) == 1
        assert changes[0].label == LABEL_CHANGED
        assert verdicts[0].verdict["is_match"] is True

    def test_cosmetic_edit_is_unchanged(self, live_llm_config) -> None:
        # Same requirement, only reformatted/whitespace -> meaning preserved.
        pkg = make_verify_package(
            source_text="The system shall log all access events.",
            cand_text="The system shall log all access events.",
        )
        cfg = live_llm_config()
        changes, _ = adjudicate_packages(
            make_scoring_result(verify=[pkg]), ChatClient(cfg), cfg
        )
        assert len(changes) == 1
        assert changes[0].label == LABEL_UNCHANGED


# ---------------------------------------------------------------------------
# Live full chain: ingest -> score -> adjudicate on the sample PDFs
# ---------------------------------------------------------------------------

class TestLiveFullChain:
    def test_stage3_picks_up_where_stage2_left_off(
        self, tmp_path: Path, live_llm_config
    ) -> None:
        if not _reachable(EMBED_BASE_URL):
            pytest.skip(f"embedding server not reachable at {EMBED_BASE_URL}")

        from stage1_ingestion.pipeline import ingest  # local import: heavy (PyMuPDF)

        samples = Path(__file__).resolve().parents[2] / "test_samples"
        ingest(samples / "sample-v2.3.pdf", "orig", tmp_path)
        ingest(samples / "sample-v2.4.pdf", "rev", tmp_path)

        embed_cfg = ScoringConfig(
            embedder_backend="api",
            embedding_model="ggml-org/embeddinggemma-300M-GGUF",
            embedding_prompt="title: none | text: {text}",
            embedding_cache_dir=None,
            api=ApiClientConfig(api_base_url=EMBED_BASE_URL, require_api_key=False),
        )
        scoring, _ = score("orig", "rev", config=embed_cfg,
                           store_dir=tmp_path, out_dir=tmp_path)
        n_packages = len(scoring.verify_packages) + len(scoring.select_packages)
        # The fixture (v2.3 -> v2.4) is known to defer real cases to the LLM.
        assert n_packages > 0

        result, dpath = adjudicate(
            "orig", "rev",
            config=live_llm_config(verdict_cache_dir=str(tmp_path / "vcache")),
            store_dir=tmp_path, out_dir=tmp_path,
        )

        # 1. Every deferred package got exactly one verdict.
        assert len(result.verdicts) == n_packages
        assert {v.package_id for v in result.verdicts} == {
            p.package_id for p in (*scoring.verify_packages, *scoring.select_packages)
        }

        # 2. Stage-2 machine-certain finals are carried over, not re-litigated.
        assert {mp.original_index for mp in scoring.unchanged} <= {
            c.original_index for c in result.unchanged
        }
        assert {v.index for v in scoring.removed} <= {
            c.original_index for c in result.removed
        }
        assert {v.index for v in scoring.added} <= {
            c.revision_index for c in result.added
        }

        # 3. Completeness + no-duplication: every chunk on each side appears in
        #    exactly one bucket (guards the reconciliation drop bug).
        from stage1_ingestion.store import load_document

        _, manifest_o = load_document(tmp_path, "orig")
        _, manifest_r = load_document(tmp_path, "rev")
        orig_seen, rev_seen = [], []
        for bucket in (result.unchanged, result.changed, result.added, result.removed):
            for c in bucket:
                if c.original_index is not None:
                    orig_seen.append(c.original_index)
                if c.revision_index is not None:
                    rev_seen.append(c.revision_index)
        assert len(orig_seen) == len(set(orig_seen))            # no duplicates
        assert len(rev_seen) == len(set(rev_seen))
        assert set(orig_seen) == set(range(manifest_o.chunk_count))  # complete
        assert set(rev_seen) == set(range(manifest_r.chunk_count))

        # 4. Persisted and round-trips.
        assert dpath == tmp_path / "orig__rev.diff.json"
        assert read_result(dpath) == result
