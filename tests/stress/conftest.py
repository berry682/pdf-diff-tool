"""Shared fixtures for the Stage-1 stress-test suite.

These helpers are independent of tests/conftest.py — stress tests do not
re-use the unit-test sample PDF or its constants.
"""

from __future__ import annotations

import os
from pathlib import Path

import pymupdf
import pytest


# Folder where the user drops real PDFs for the heuristic-quality probes.
# When empty (or missing), corpus-driven tests skip and the report lean on
# synthetic-only coverage.
CORPUS_DIR = Path(__file__).parent / "corpus"

# Where machine-readable artifacts (dumps, distributions) are written so that
# STRESS_REPORT.md can quote them.  Cleaned per session.
ARTIFACTS_DIR = Path(__file__).parent / "artifacts"


@pytest.fixture(scope="session")
def corpus_pdfs() -> list[Path]:
    """All PDFs in tests/stress/corpus/, sorted for deterministic ordering."""
    if not CORPUS_DIR.exists():
        return []
    return sorted(p for p in CORPUS_DIR.iterdir() if p.suffix.lower() == ".pdf")


@pytest.fixture(scope="session")
def artifacts_dir() -> Path:
    """Output directory for human-reviewable dumps.  Created on demand."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    return ARTIFACTS_DIR


# ---------------------------------------------------------------------------
# Helpers for generating one-off pathological PDFs used by Category A.
# ---------------------------------------------------------------------------


def make_blank_page_pdf(out: Path) -> Path:
    """A single page with no text content at all."""
    doc = pymupdf.open()
    doc.new_page(width=595.0, height=842.0)
    doc.save(str(out), no_new_id=True)
    doc.close()
    return out


def make_image_only_pdf(out: Path) -> Path:
    """A single page containing only a drawn rectangle (no text layer)."""
    doc = pymupdf.open()
    page = doc.new_page(width=595.0, height=842.0)
    page.draw_rect(pymupdf.Rect(100, 100, 400, 400), color=(0, 0, 0), fill=(0.5, 0.5, 0.5))
    doc.save(str(out), no_new_id=True)
    doc.close()
    return out


def make_rotated_page_pdf(out: Path) -> Path:
    """A single page with rotation=90 and some text."""
    doc = pymupdf.open()
    page = doc.new_page(width=595.0, height=842.0)
    page.insert_text((72.0, 100.0), "Rotated content lives here.",
                     fontsize=11.0, fontname="helv")
    page.set_rotation(90)
    doc.save(str(out), no_new_id=True)
    doc.close()
    return out


def make_truncated_pdf(out: Path, src: Path) -> Path:
    """Copy *src* but drop the last 200 bytes — corrupts xref / trailer."""
    data = src.read_bytes()
    out.write_bytes(data[:-200])
    return out


def make_encrypted_pdf(out: Path) -> Path:
    """A password-protected PDF (owner & user password set)."""
    doc = pymupdf.open()
    page = doc.new_page(width=595.0, height=842.0)
    page.insert_text((72.0, 100.0), "Secret content.", fontsize=11.0, fontname="helv")
    doc.save(
        str(out),
        no_new_id=True,
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner-secret",
        user_pw="user-secret",
        permissions=pymupdf.PDF_PERM_ACCESSIBILITY,
    )
    doc.close()
    return out
