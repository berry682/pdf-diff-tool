"""Tests for stage1_ingestion.store.save_document / load_document."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from stage1_ingestion.models import Chunk, Manifest
from stage1_ingestion.store import load_document, save_document


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _chunk(index: int, text: str, section_path: tuple[str, ...] = ()) -> Chunk:
    return Chunk(
        doc_id="test-doc",
        index=index,
        text=text,
        section_path=section_path,
        page_no=0,
        char_start=0,
        char_end=len(text),
        content_hash="a" * 64,
    )


def _manifest(chunk_count: int) -> Manifest:
    return Manifest(
        doc_id="test-doc",
        source_path="/path/to/doc.pdf",
        pipeline_version="0.1.0",
        config={"heading_size_ratio": 1.15, "gap_ratio": 1.5},
        chunk_count=chunk_count,
        created_at="2026-06-08T12:00:00Z",
    )


@pytest.fixture
def saved(tmp_path: Path):
    chunks = [
        _chunk(0, "First paragraph.",                    ()),
        _chunk(1, "Second paragraph.",                   ("Introduction",)),
        _chunk(2, "Third paragraph with unicode: café.", ("Introduction", "Background")),
    ]
    manifest = _manifest(len(chunks))
    jsonl_path = save_document(chunks, manifest, tmp_path)
    return chunks, manifest, jsonl_path, tmp_path


# ---------------------------------------------------------------------------
# save_document
# ---------------------------------------------------------------------------

class TestSaveDocument:
    def test_returns_jsonl_path(self, saved) -> None:
        _, _, jsonl_path, _ = saved
        assert str(jsonl_path).endswith(".chunks.jsonl")
        assert jsonl_path.exists()

    def test_manifest_file_exists(self, saved) -> None:
        _, manifest, _, out_dir = saved
        assert (out_dir / f"{manifest.doc_id}.manifest.json").exists()

    def test_jsonl_line_count_equals_chunk_count(self, saved) -> None:
        chunks, _, jsonl_path, _ = saved
        lines = [ln for ln in jsonl_path.read_text("utf-8").splitlines() if ln.strip()]
        assert len(lines) == len(chunks)

    def test_each_jsonl_line_is_valid_json(self, saved) -> None:
        _, _, jsonl_path, _ = saved
        for line in jsonl_path.read_text("utf-8").splitlines():
            if line.strip():
                json.loads(line)  # must not raise

    def test_chunk_lines_contain_no_timestamps(self, saved) -> None:
        _, _, jsonl_path, _ = saved
        content = jsonl_path.read_text("utf-8")
        assert "created_at" not in content

    def test_keys_sorted(self, saved) -> None:
        _, _, jsonl_path, _ = saved
        first_line = jsonl_path.read_text("utf-8").splitlines()[0]
        keys = list(json.loads(first_line).keys())
        assert keys == sorted(keys)

    def test_unicode_preserved(self, saved) -> None:
        _, _, jsonl_path, _ = saved
        raw = jsonl_path.read_text("utf-8")
        assert "café" in raw  # ensure_ascii=False keeps the literal character


# ---------------------------------------------------------------------------
# load_document
# ---------------------------------------------------------------------------

class TestLoadDocument:
    def test_chunk_count(self, saved) -> None:
        chunks, _, _, out_dir = saved
        loaded, _ = load_document(out_dir, "test-doc")
        assert len(loaded) == len(chunks)

    def test_chunks_field_for_field_equal(self, saved) -> None:
        chunks, _, _, out_dir = saved
        loaded, _ = load_document(out_dir, "test-doc")
        assert loaded == chunks

    def test_section_path_is_tuple(self, saved) -> None:
        _, _, _, out_dir = saved
        loaded, _ = load_document(out_dir, "test-doc")
        for chunk in loaded:
            assert isinstance(chunk.section_path, tuple)

    def test_empty_section_path_round_trips(self, saved) -> None:
        _, _, _, out_dir = saved
        loaded, _ = load_document(out_dir, "test-doc")
        assert loaded[0].section_path == ()

    def test_nested_section_path_round_trips(self, saved) -> None:
        _, _, _, out_dir = saved
        loaded, _ = load_document(out_dir, "test-doc")
        assert loaded[2].section_path == ("Introduction", "Background")

    def test_manifest_pipeline_version(self, saved) -> None:
        _, manifest, _, out_dir = saved
        _, loaded_manifest = load_document(out_dir, "test-doc")
        assert loaded_manifest.pipeline_version == manifest.pipeline_version

    def test_manifest_chunk_count(self, saved) -> None:
        _, manifest, _, out_dir = saved
        _, loaded_manifest = load_document(out_dir, "test-doc")
        assert loaded_manifest.chunk_count == manifest.chunk_count

    def test_manifest_config_round_trips(self, saved) -> None:
        _, manifest, _, out_dir = saved
        _, loaded_manifest = load_document(out_dir, "test-doc")
        assert loaded_manifest.config == manifest.config

    def test_creates_out_dir_if_absent(self, tmp_path: Path) -> None:
        new_dir = tmp_path / "nested" / "subdir"
        chunks = [_chunk(0, "Hello.")]
        save_document(chunks, _manifest(1), new_dir)
        loaded, _ = load_document(new_dir, "test-doc")
        assert len(loaded) == 1
