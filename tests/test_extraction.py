"""Tests for stage1_ingestion.extraction.extract_blocks."""

from pathlib import Path
from statistics import median

import pytest

from stage1_ingestion.extraction import extract_blocks
from stage1_ingestion.models import Block


def test_extract_blocks_nonempty(sample_pdf: Path) -> None:
    blocks = extract_blocks(sample_pdf)
    assert len(blocks) > 0, "extract_blocks returned an empty list"


def test_all_results_are_block_instances(sample_pdf: Path) -> None:
    for blk in extract_blocks(sample_pdf):
        assert isinstance(blk, Block)


def test_page_order_preserved(sample_pdf: Path) -> None:
    """Blocks must be returned in page-then-block order (never sorted)."""
    blocks = extract_blocks(sample_pdf)
    page_nos = [b.page_no for b in blocks]
    assert page_nos == sorted(page_nos), "page_no order is not monotonically non-decreasing"

    for page_no in range(3):
        page_blocks = [b for b in blocks if b.page_no == page_no]
        block_nos = [b.block_no for b in page_blocks]
        assert block_nos == list(range(len(block_nos))), (
            f"page {page_no}: block_no sequence is not 0-based contiguous: {block_nos}"
        )


def test_heading_font_size_larger_than_body_median(sample_pdf: Path) -> None:
    """Heading blocks must have a font_size visibly above the median body size."""
    blocks = extract_blocks(sample_pdf)
    # The fixture uses HEAD_SIZE=14 for headings and BODY_SIZE=11 for body.
    # Collect all sizes, split by whether the text is a known heading.
    heading_keywords = {"1. Introduction", "2. Methods", "2.1 Setup", "Conclusions"}
    heading_sizes = [
        b.font_size for b in blocks
        if any(kw in b.text for kw in heading_keywords)
    ]
    body_sizes = [
        b.font_size for b in blocks
        if not any(kw in b.text for kw in heading_keywords)
        and b.font_size > 0
    ]
    assert heading_sizes, "no heading blocks found"
    assert body_sizes, "no body blocks found"
    median_body = median(body_sizes)
    for hs in heading_sizes:
        assert hs > median_body, (
            f"heading size {hs} is not above body median {median_body}"
        )


def test_header_furniture_present(sample_pdf: Path) -> None:
    """'ACME Confidential' must appear as a block on every page."""
    blocks = extract_blocks(sample_pdf)
    for page_no in range(3):
        page_blocks = [b for b in blocks if b.page_no == page_no]
        texts = [b.text for b in page_blocks]
        assert any("ACME Confidential" in t for t in texts), (
            f"page {page_no}: header 'ACME Confidential' not found in {texts}"
        )


def test_footer_furniture_present(sample_pdf: Path) -> None:
    """'Page N' footer must appear on every page."""
    blocks = extract_blocks(sample_pdf)
    for page_no in range(3):
        page_blocks = [b for b in blocks if b.page_no == page_no]
        texts = [b.text for b in page_blocks]
        assert any("Page" in t for t in texts), (
            f"page {page_no}: footer 'Page N' not found in {texts}"
        )


def test_known_body_fragment_present(sample_pdf: Path) -> None:
    """A known body sentence must be present somewhere in the extracted blocks."""
    blocks = extract_blocks(sample_pdf)
    all_text = "\n".join(b.text for b in blocks)
    assert "This document describes the ACME system" in all_text
    assert "We evaluated three approaches" in all_text


def test_fi_ligature_preserved(sample_pdf: Path) -> None:
    """The fi-ligature (U+FB01) must survive extraction unchanged."""
    from tests.conftest import UNICODE_FONT_PATH
    if UNICODE_FONT_PATH is None:
        pytest.skip("no TrueType font with U+FB01 found on this system")
    blocks = extract_blocks(sample_pdf)
    all_text = "".join(b.text for b in blocks)
    assert "ﬁ" in all_text, "fi-ligature U+FB01 was lost during extraction"


def test_hyphenated_line_break_preserved(sample_pdf: Path) -> None:
    """'inter-' and 'national' must appear on separate lines within one block,
    i.e. joined by a newline, so the dehyphenation stage can find them."""
    blocks = extract_blocks(sample_pdf)
    found = any("inter-\nnational" in b.text for b in blocks)
    assert found, (
        "hyphenated line-break 'inter-\\nnational' not found; "
        "extraction may have collapsed newlines prematurely"
    )


def test_bold_headings_detected(sample_pdf: Path) -> None:
    """Heading blocks inserted as bold must be detected as is_bold=True."""
    blocks = extract_blocks(sample_pdf)
    heading_keywords = {"1. Introduction", "2. Methods", "2.1 Setup", "Conclusions"}
    for blk in blocks:
        if any(kw in blk.text for kw in heading_keywords):
            assert blk.is_bold, (
                f"heading block not detected as bold: {blk.text!r}"
            )


def test_bbox_is_four_floats(sample_pdf: Path) -> None:
    for blk in extract_blocks(sample_pdf):
        assert len(blk.bbox) == 4
        assert all(isinstance(v, float) for v in blk.bbox)
