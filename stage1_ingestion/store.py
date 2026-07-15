"""Persist and retrieve chunks and manifests on the local filesystem."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from stage1_ingestion.models import Chunk, Manifest


def save_document(
    chunks: list[Chunk],
    manifest: Manifest,
    out_dir: str | Path,
) -> Path:
    """Write chunks and manifest for one document to *out_dir*.

    Writes two files:

    * ``{doc_id}.chunks.jsonl`` — one JSON object per chunk, per line.
      Tuples are serialized as JSON arrays.  Keys are sorted.  No timestamps.
    * ``{doc_id}.manifest.json`` — the full :class:`~stage1_ingestion.models.Manifest`.

    Args:
        chunks: Hashed chunks to persist.
        manifest: Document-level metadata.
        out_dir: Directory to write into (created if absent).

    Returns:
        Path to the written ``.chunks.jsonl`` file.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = out_dir / f"{manifest.doc_id}.chunks.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(
                json.dumps(dataclasses.asdict(chunk), sort_keys=True, ensure_ascii=False)
                + "\n"
            )

    manifest_path = out_dir / f"{manifest.doc_id}.manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(
            dataclasses.asdict(manifest),
            fh,
            sort_keys=True,
            ensure_ascii=False,
            indent=2,
        )

    return jsonl_path


def load_document(
    out_dir: str | Path,
    doc_id: str,
) -> tuple[list[Chunk], Manifest]:
    """Read chunks and manifest previously written by :func:`save_document`.

    ``section_path`` is restored as a :class:`tuple` (JSON arrays become lists
    during serialization).

    Args:
        out_dir: Directory that contains the files.
        doc_id: Document identifier used to locate the files.

    Returns:
        ``(chunks, manifest)`` pair.
    """
    out_dir = Path(out_dir)

    jsonl_path = out_dir / f"{doc_id}.chunks.jsonl"
    chunks: list[Chunk] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                row = json.loads(line)
                row["section_path"] = tuple(row["section_path"])
                chunks.append(Chunk(**row))

    manifest_path = out_dir / f"{doc_id}.manifest.json"
    with manifest_path.open("r", encoding="utf-8") as fh:
        manifest = Manifest(**json.load(fh))

    return chunks, manifest
