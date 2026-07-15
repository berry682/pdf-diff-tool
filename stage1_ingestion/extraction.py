"""Extract raw text blocks from a PDF using PyMuPDF.

Each page is processed with ``page.get_text("dict")`` which returns a nested
structure of blocks → lines → spans.  Only text blocks (type 0) are kept;
image blocks are silently skipped.

Bold detection uses two independent signals and takes a majority vote:
  1. The span ``flags`` field: PyMuPDF 1.18+ defines ``TEXT_FONT_BOLD = 16``
     (i.e. bit 4, value 2**4).  Verified against PyMuPDF 1.27.2.3 where
     ``pymupdf.TEXT_FONT_BOLD == 16``.
  2. The span ``font`` name containing the substring "bold" or "black"
     (case-insensitive), which covers fonts that set the name but not the flag.
"""

from __future__ import annotations

import re
from pathlib import Path
from statistics import mode

import pymupdf
from pymupdf.mupdf import FzErrorBase  # base class for libmupdf-level errors

from stage1_ingestion.errors import (
    CorruptDocumentError,
    EmptyDocumentError,
    EncryptedDocumentError,
)
from stage1_ingestion.models import Block

# Bold flag as documented and verified in PyMuPDF 1.27.2.3.
# pymupdf.TEXT_FONT_BOLD == 16 == 2**4 (bit 4 of the span "flags" integer).
_BOLD_FLAG: int = pymupdf.TEXT_FONT_BOLD  # 16

# Font-name substrings that indicate a bold face even when the flag is absent.
_BOLD_NAME_RE = re.compile(r"bold|black", re.IGNORECASE)


def _span_is_bold(span: dict) -> bool:
    """Return True if either the flag bit or the font name signals bold."""
    flag_bold = bool(span.get("flags", 0) & _BOLD_FLAG)
    name_bold = bool(_BOLD_NAME_RE.search(span.get("font", "")))
    return flag_bold or name_bold


def _block_text(block: dict) -> str:
    """Join spans → lines with '\n', preserving intra-block line structure.

    We deliberately keep newlines so that the dehyphenation stage can
    detect words split across lines (e.g. "inter-\nnational").
    Whitespace within a span is left untouched; that is normalization's job.
    """
    line_texts: list[str] = []
    for line in block.get("lines", []):
        span_texts = [span["text"] for span in line.get("spans", [])]
        line_texts.append("".join(span_texts))
    return "\n".join(line_texts)


def _block_font_size(block: dict) -> float:
    """Return the most common rounded span size in the block.

    Rounding to one decimal place keeps sizes like 10.5 and 11.0 distinct
    while collapsing sub-pixel rendering noise.
    """
    sizes: list[float] = []
    for line in block.get("lines", []):
        for span in line.get("spans", []):
            if span.get("text", "").strip():  # ignore whitespace-only spans
                sizes.append(round(span["size"], 1))
    if not sizes:
        return 0.0
    # mode() returns the first-seen most-common value (deterministic for ties).
    return mode(sizes)


def _block_is_bold(block: dict) -> bool:
    """Return True when the majority of (non-whitespace) spans are bold."""
    bold_count = 0
    total = 0
    for line in block.get("lines", []):
        for span in line.get("spans", []):
            if span.get("text", "").strip():
                total += 1
                if _span_is_bold(span):
                    bold_count += 1
    if total == 0:
        return False
    return bold_count > total / 2


def extract_blocks(pdf_path: str | Path) -> list[Block]:
    """Open *pdf_path* and return one :class:`~stage1_ingestion.models.Block` per text
    block, in page-then-original-order (i.e. the order PyMuPDF returns them).

    No sorting, filtering, or normalisation is applied here; those are the
    responsibility of downstream stages.  The only IO in the pipeline happens
    in this function.

    Args:
        pdf_path: Path to the PDF file to ingest.

    Returns:
        A flat list of :class:`~stage1_ingestion.models.Block` objects.
    """
    blocks: list[Block] = []
    try:
        doc = pymupdf.open(str(pdf_path))
    except pymupdf.EmptyFileError as exc:
        # EmptyFileError is a subclass of FileDataError; catch it first.
        raise EmptyDocumentError(f"PDF is empty: {pdf_path}") from exc
    except pymupdf.FileDataError as exc:
        raise CorruptDocumentError(f"PDF is malformed: {pdf_path}") from exc

    try:
        if doc.needs_pass:
            raise EncryptedDocumentError(
                f"PDF is password-protected: {pdf_path}"
            )
        try:
            for page_no, page in enumerate(doc):
                page_dict = page.get_text("dict")
                block_no = 0
                for raw_block in page_dict.get("blocks", []):
                    # Skip image blocks (type 1) and any other non-text types.
                    if raw_block.get("type") != 0:
                        continue

                    text = _block_text(raw_block)
                    # Skip completely empty blocks (can appear at page margins).
                    if not text.strip():
                        continue

                    blocks.append(Block(
                        page_no=page_no,
                        block_no=block_no,
                        bbox=tuple(raw_block["bbox"]),  # (x0, y0, x1, y1)
                        text=text,
                        font_size=_block_font_size(raw_block),
                        is_bold=_block_is_bold(raw_block),
                    ))
                    block_no += 1
        except FzErrorBase as exc:
            # libmupdf-level decode errors during page traversal — surface
            # as a structural-corruption failure.
            raise CorruptDocumentError(f"PDF is malformed: {pdf_path}") from exc
    finally:
        doc.close()
    return blocks
