"""Attach deterministic content hashes to normalized chunks."""

from __future__ import annotations

import hashlib
from dataclasses import replace as dc_replace

from stage1_ingestion.models import Chunk


def add_hashes(chunks: list[Chunk]) -> list[Chunk]:
    """Return new chunks with ``content_hash`` set to the SHA-256 of the text.

    Only ``chunk.text`` (the normalized paragraph text) is hashed — no
    metadata, offsets, or timestamps — so identical content across different
    documents produces identical hashes.  That collision is the intended
    exact-match key for the Stage-2 diff.

    Args:
        chunks: Chunks as returned by :func:`stage1_ingestion.chunking.chunk_paragraphs`.

    Returns:
        New list of new :class:`~stage1_ingestion.models.Chunk` instances; input is
        not mutated.
    """
    return [
        dc_replace(c, content_hash=hashlib.sha256(c.text.encode("utf-8")).hexdigest())
        for c in chunks
    ]
