"""Integration tests for stage1_ingestion.pipeline.ingest."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from stage1_ingestion.pipeline import ingest
from stage1_ingestion.store import load_document

# UNICODE_FONT_PATH controls whether the fi-ligature / curly-quote tests run.
# Imported from conftest; fall back to None if the import fails for any reason.
try:
    from conftest import UNICODE_FONT_PATH
except ImportError:
    UNICODE_FONT_PATH = None


# ---------------------------------------------------------------------------
# Session-scoped fixture: run the pipeline once and share the result.
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def ingested(
    sample_pdf: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple:
    out_dir = tmp_path_factory.mktemp("pipeline_out")
    manifest = ingest(sample_pdf, "test-doc", out_dir)
    chunks, loaded_manifest = load_document(out_dir, "test-doc")
    return chunks, loaded_manifest, out_dir


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestIngest:
    def test_no_furniture_in_chunks(self, ingested) -> None:
        chunks, _, _ = ingested
        for chunk in chunks:
            assert "ACME Confidential" not in chunk.text
            assert not chunk.text.startswith("Page ")

    def test_section_path_populated(self, ingested) -> None:
        chunks, _, _ = ingested
        assert any(len(c.section_path) > 0 for c in chunks)

    def test_all_chunks_have_64hex_hash(self, ingested) -> None:
        chunks, _, _ = ingested
        assert chunks, "pipeline produced no chunks"
        for chunk in chunks:
            assert re.fullmatch(r"[0-9a-f]{64}", chunk.content_hash), (
                f"bad hash on chunk {chunk.index}: {chunk.content_hash!r}"
            )

    def test_output_files_exist(self, ingested) -> None:
        _, _, out_dir = ingested
        assert (out_dir / "test-doc.chunks.jsonl").exists()
        assert (out_dir / "test-doc.manifest.json").exists()

    def test_manifest_chunk_count_matches(self, ingested) -> None:
        chunks, manifest, _ = ingested
        assert manifest.chunk_count == len(chunks)

    def test_manifest_pipeline_version_set(self, ingested) -> None:
        _, manifest, _ = ingested
        assert manifest.pipeline_version  # non-empty string

    def test_fi_ligature_normalized(self, ingested) -> None:
        if UNICODE_FONT_PATH is None:
            pytest.skip("no Unicode font with U+FB01 found on this system")
        chunks, _, _ = ingested
        all_text = " ".join(c.text for c in chunks)
        # NFKC folds U+FB01 ﬁ → fi; the raw ligature must not survive.
        assert "ﬁ" not in all_text

    def test_curly_quotes_normalized(self, ingested) -> None:
        if UNICODE_FONT_PATH is None:
            pytest.skip("no Unicode font with U+FB01 found on this system")
        chunks, _, _ = ingested
        all_text = " ".join(c.text for c in chunks)
        assert "“" not in all_text  # " LEFT DOUBLE QUOTATION MARK
        assert "”" not in all_text  # " RIGHT DOUBLE QUOTATION MARK

    def test_hyphenation_normalized(self, ingested) -> None:
        # "inter-\nnational" is in one PyMuPDF block (two adjacent insert_text
        # calls at normal line spacing); dehyphenation must rejoin it.
        chunks, _, _ = ingested
        all_text = " ".join(c.text for c in chunks)
        assert "international" in all_text


# ---------------------------------------------------------------------------
# Determinism test — two independent runs must produce bit-identical chunks.
# ---------------------------------------------------------------------------

def test_determinism(
    sample_pdf: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    dir1 = tmp_path_factory.mktemp("det_run1")
    dir2 = tmp_path_factory.mktemp("det_run2")
    ingest(sample_pdf, "doc", dir1)
    ingest(sample_pdf, "doc", dir2)
    chunks1, _ = load_document(dir1, "doc")
    chunks2, _ = load_document(dir2, "doc")

    assert len(chunks1) == len(chunks2), (
        f"run 1 produced {len(chunks1)} chunks, run 2 produced {len(chunks2)}"
    )
    for c1, c2 in zip(chunks1, chunks2):
        assert c1.text == c2.text
        assert c1.content_hash == c2.content_hash
        assert c1.section_path == c2.section_path
        assert c1.char_start == c2.char_start
        assert c1.char_end == c2.char_end
