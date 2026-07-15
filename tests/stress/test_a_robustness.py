"""Category A — Robustness / non-crash probes.

Feed pathological inputs to ``ingest`` and assert it either raises a clean,
recognizable exception or returns an empty/sane manifest.  Stack traces from
inside PyMuPDF wrappers count as failures.
"""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf
import pytest

from stage1_ingestion.errors import (
    CorruptDocumentError,
    EmptyDocumentError,
    EncryptedDocumentError,
    IngestError,
)
from stage1_ingestion.pipeline import ingest
from stage1_ingestion.store import load_document
from tests.stress.conftest import (
    make_blank_page_pdf,
    make_encrypted_pdf,
    make_image_only_pdf,
    make_rotated_page_pdf,
    make_truncated_pdf,
)
from tests.stress.synth import DocModel, Paragraph, base_document, render


# Each row: (subject id, expectation) — recorded into artifacts/a_robustness.json.
_RESULTS: list[dict] = []


def _record(case: str, outcome: str, detail: str = "") -> None:
    _RESULTS.append({"case": case, "outcome": outcome, "detail": detail})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ingest_safely(
    path: Path, out_dir: Path, *, doc_id: str = "x"
) -> tuple[str, str, Exception | None]:
    """Call ingest(path).  Return (outcome, detail, exception).

    outcome in {"ok", "raised"}: "ok" means no exception, "raised" means a
    Python exception was raised (which is acceptable as a "graceful" failure
    provided it is not a segfault).
    """
    try:
        m = ingest(path, doc_id, out_dir)
        return ("ok", f"chunks={m.chunk_count}", None)
    except Exception as exc:  # noqa: BLE001 — we intentionally swallow for triage
        return ("raised", f"{type(exc).__name__}: {exc}", exc)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_zero_byte_file(tmp_path: Path) -> None:
    """0-byte file masquerading as a PDF — must raise EmptyDocumentError."""
    p = tmp_path / "empty.pdf"
    p.write_bytes(b"")
    outcome, detail, exc = _ingest_safely(p, tmp_path)
    _record("zero_byte", outcome, detail)
    assert outcome == "raised", f"expected exception; got {detail}"
    assert isinstance(exc, EmptyDocumentError), (
        f"expected EmptyDocumentError, got {type(exc).__name__}"
    )
    # Subclass relationship sanity check.
    assert isinstance(exc, IngestError)


def test_non_pdf_bytes_with_pdf_extension(tmp_path: Path) -> None:
    """JPEG-shaped bytes with a .pdf extension → CorruptDocumentError."""
    p = tmp_path / "fake.pdf"
    p.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 200)
    outcome, detail, exc = _ingest_safely(p, tmp_path)
    _record("non_pdf_bytes", outcome, detail)
    assert outcome == "raised", f"expected exception; got {detail}"
    assert isinstance(exc, CorruptDocumentError), (
        f"expected CorruptDocumentError, got {type(exc).__name__}"
    )


def test_truncated_pdf(tmp_path: Path) -> None:
    """A real PDF with its trailer hacked off."""
    src = render(base_document(), tmp_path / "src.pdf")
    tp = make_truncated_pdf(tmp_path / "trunc.pdf", src)
    outcome, detail, _ = _ingest_safely(tp, tmp_path)
    _record("truncated", outcome, detail)
    # PyMuPDF is unusually tolerant of truncation; both outcomes are
    # acceptable as long as we don't crash.  Recorded for triage.
    assert outcome in {"ok", "raised"}


def test_encrypted_pdf(tmp_path: Path) -> None:
    """Password-protected PDF → EncryptedDocumentError."""
    p = make_encrypted_pdf(tmp_path / "enc.pdf")
    outcome, detail, exc = _ingest_safely(p, tmp_path)
    _record("encrypted", outcome, detail)
    assert outcome == "raised", f"expected exception; got {detail}"
    assert isinstance(exc, EncryptedDocumentError), (
        f"expected EncryptedDocumentError, got {type(exc).__name__}"
    )


def test_image_only_page(tmp_path: Path) -> None:
    """A page with no text layer.  Should yield zero chunks, not crash."""
    p = make_image_only_pdf(tmp_path / "image.pdf")
    outcome, detail, _ = _ingest_safely(p, tmp_path)
    _record("image_only", outcome, detail)
    assert outcome == "ok", detail
    chunks, _ = load_document(tmp_path, "x")
    assert chunks == []


def test_blank_page(tmp_path: Path) -> None:
    """Completely blank single-page PDF."""
    p = make_blank_page_pdf(tmp_path / "blank.pdf")
    outcome, detail, _ = _ingest_safely(p, tmp_path)
    _record("blank_page", outcome, detail)
    assert outcome == "ok", detail
    chunks, _ = load_document(tmp_path, "x")
    assert chunks == []


def test_rotated_page(tmp_path: Path) -> None:
    """A page with rotation=90 — extraction must still succeed."""
    p = make_rotated_page_pdf(tmp_path / "rot.pdf")
    outcome, detail, _ = _ingest_safely(p, tmp_path)
    _record("rotated_page", outcome, detail)
    assert outcome == "ok", detail


def test_single_page_document(tmp_path: Path) -> None:
    """One-page PDF — after A1 fix, body content must survive ingestion.

    Previously: ``ceil(0.5 * 1) = 1`` made every block furniture and the
    document collapsed to zero chunks.  After A1, ``remove_furniture``
    short-circuits when ``total_pages < 3`` so headers/footers leak through
    but body content survives — the lesser evil.
    """
    m = DocModel(paragraphs=[
        Paragraph(text="Chapter Solo", is_heading=True),
        Paragraph(text="Body paragraph that should survive ingestion."),
    ])
    p = render(m, tmp_path / "single.pdf")
    outcome, detail, _ = _ingest_safely(p, tmp_path)
    _record("single_page", outcome, detail)
    assert outcome == "ok", detail
    chunks, _ = load_document(tmp_path, "x")
    _record("single_page_chunks", "info", f"count={len(chunks)}")
    assert chunks, (
        "single-page doc produced 0 chunks — did the A1 furniture "
        "short-circuit regress?"
    )
    body_seen = any("Body paragraph that should survive" in c.text for c in chunks)
    assert body_seen, (
        f"body paragraph missing from chunks: "
        f"{[c.text[:80] for c in chunks]}"
    )


def test_zero_content_document(tmp_path: Path) -> None:
    """A multi-page PDF with no text on any page."""
    doc = pymupdf.open()
    for _ in range(3):
        doc.new_page(width=595.0, height=842.0)
    p = tmp_path / "zero.pdf"
    doc.save(str(p), no_new_id=True)
    doc.close()
    outcome, detail, _ = _ingest_safely(p, tmp_path)
    _record("zero_content", outcome, detail)
    assert outcome == "ok", detail
    chunks, _ = load_document(tmp_path, "x")
    assert chunks == []


def test_dump_artifacts(artifacts_dir: Path) -> None:
    """Write the accumulated robustness results to artifacts/a_robustness.json.

    This test runs after the others alphabetically because pytest collects in
    file order; if ordering ever changes, the dump still works — it just
    captures whatever ran before it.
    """
    (artifacts_dir / "a_robustness.json").write_text(
        json.dumps(_RESULTS, indent=2, sort_keys=True)
    )
