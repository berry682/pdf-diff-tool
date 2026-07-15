"""Tests for stage1_ingestion.hashing.add_hashes."""

from __future__ import annotations

import hashlib

from stage1_ingestion.hashing import add_hashes
from stage1_ingestion.models import Chunk


def _chunk(text: str, index: int = 0) -> Chunk:
    return Chunk(
        doc_id="doc1",
        index=index,
        text=text,
        section_path=(),
        page_no=0,
        char_start=0,
        char_end=len(text),
        content_hash="",
    )


# Precomputed reference: sha256("hello world")
_HELLO_DIGEST = hashlib.sha256("hello world".encode("utf-8")).hexdigest()


class TestAddHashes:
    def test_hash_is_64_hex_chars(self) -> None:
        (chunk,) = add_hashes([_chunk("any text")])
        assert len(chunk.content_hash) == 64
        assert all(c in "0123456789abcdef" for c in chunk.content_hash)

    def test_identical_text_identical_hash(self) -> None:
        a, b = add_hashes([_chunk("same text", 0), _chunk("same text", 1)])
        assert a.content_hash == b.content_hash

    def test_different_text_different_hash(self) -> None:
        a, b = add_hashes([_chunk("text A"), _chunk("text B")])
        assert a.content_hash != b.content_hash

    def test_known_digest_locked(self) -> None:
        # Locks the exact algorithm and encoding — must never change.
        (chunk,) = add_hashes([_chunk("hello world")])
        assert chunk.content_hash == _HELLO_DIGEST

    def test_stable_across_two_calls(self) -> None:
        original = [_chunk("stable text")]
        first = add_hashes(original)
        second = add_hashes(original)
        assert first[0].content_hash == second[0].content_hash

    def test_input_not_mutated(self) -> None:
        original = [_chunk("immutable")]
        add_hashes(original)
        assert original[0].content_hash == ""

    def test_empty_input(self) -> None:
        assert add_hashes([]) == []

    def test_hash_ignores_metadata(self) -> None:
        # Same text, different doc_id / index / page_no → same hash.
        a = Chunk("doc-A", 0, "shared text", (), 0, 0, 11, "")
        b = Chunk("doc-B", 9, "shared text", (), 5, 0, 11, "")
        ha, hb = add_hashes([a, b])
        assert ha.content_hash == hb.content_hash
