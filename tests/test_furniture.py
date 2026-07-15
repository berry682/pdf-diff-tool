"""Tests for stage1_ingestion.furniture.remove_furniture."""

import math

import pytest

from stage1_ingestion.furniture import remove_furniture, _repetition_key
from stage1_ingestion.models import Block


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _block(page_no: int, y0: float, text: str, x0: float = 72.0) -> Block:
    return Block(
        page_no=page_no,
        block_no=0,
        bbox=(x0, y0, x0 + 200.0, y0 + 12.0),
        text=text,
        font_size=11.0,
        is_bold=False,
    )


# ---------------------------------------------------------------------------
# Shared 3-page fixture (built in module scope to keep tests readable)
# ---------------------------------------------------------------------------
#
# Layout (y_tol=2.0 default):
#   y=20   → band 10  : "ACME Confidential"  on pages 0, 1, 2  → furniture
#   y=810  → band 405 : "Page N" (N=1,2,3)   on pages 0, 1, 2  → furniture
#   y=100  → band 50  : unique body A/B/C     on pages 0, 1, 2  → kept
#   y=200  → band 100 : unique body D/E/F     on pages 0, 1, 2  → kept
#   y=300  → band 150 : "Notes" only page 2   count=1 < 2       → kept
#
# threshold = ceil(0.5 * 3) = 2

HEADER_TEXT = "ACME Confidential"
FOOTER_TEXTS = {0: "Page 1", 1: "Page 2", 2: "Page 3"}
BODY_A = ["Introduction paragraph.", "Background context.", "Overview section."]
BODY_B = ["Methodology details.", "Experimental setup.", "Procedure steps."]
ONCE_ONLY_TEXT = "Notes for reviewer."   # only on page 2 → count=1 → kept


def _make_blocks() -> list[Block]:
    blocks: list[Block] = []
    for page in range(3):
        blocks.append(_block(page, y0=20.0,  text=HEADER_TEXT))
        blocks.append(_block(page, y0=810.0, text=FOOTER_TEXTS[page]))
        blocks.append(_block(page, y0=100.0, text=BODY_A[page]))
        blocks.append(_block(page, y0=200.0, text=BODY_B[page]))
    # Once-only body block on page 2
    blocks.append(_block(2, y0=300.0, text=ONCE_ONLY_TEXT))
    return blocks


ALL_BLOCKS = _make_blocks()


# ---------------------------------------------------------------------------
# Core behaviour
# ---------------------------------------------------------------------------

def test_headers_removed() -> None:
    result = remove_furniture(ALL_BLOCKS)
    result_texts = [b.text for b in result]
    assert HEADER_TEXT not in result_texts, "running header was not removed"


def test_footers_removed() -> None:
    result = remove_furniture(ALL_BLOCKS)
    result_texts = [b.text for b in result]
    for footer in FOOTER_TEXTS.values():
        assert footer not in result_texts, f"footer '{footer}' was not removed"


def test_body_blocks_kept() -> None:
    result = remove_furniture(ALL_BLOCKS)
    result_texts = [b.text for b in result]
    for text in BODY_A + BODY_B:
        assert text in result_texts, f"body block '{text}' was incorrectly removed"


def test_once_only_block_kept() -> None:
    """A block appearing on only one page must survive (count < threshold)."""
    result = remove_furniture(ALL_BLOCKS)
    assert any(b.text == ONCE_ONLY_TEXT for b in result), (
        f"once-only block '{ONCE_ONLY_TEXT}' was wrongly classified as furniture"
    )


def test_exact_survivor_count() -> None:
    # 3 pages × 2 body rows + 1 once-only = 7 survivors; 3 headers + 3 footers removed
    result = remove_furniture(ALL_BLOCKS)
    assert len(result) == 7, f"expected 7 survivors, got {len(result)}"


# ---------------------------------------------------------------------------
# Pure-function contract
# ---------------------------------------------------------------------------

def test_returns_new_list() -> None:
    result = remove_furniture(ALL_BLOCKS)
    assert result is not ALL_BLOCKS


def test_input_not_mutated() -> None:
    original = _make_blocks()
    snapshot = list(original)
    remove_furniture(original)
    assert original == snapshot


def test_input_order_preserved() -> None:
    """Survivors must appear in the same relative order as in the input."""
    result = remove_furniture(ALL_BLOCKS)
    # Collect survivor indices in the original list
    survivor_positions = [ALL_BLOCKS.index(b) for b in result]
    assert survivor_positions == sorted(survivor_positions)


# ---------------------------------------------------------------------------
# Digit masking — "Page N" variants share a key
# ---------------------------------------------------------------------------

def test_digit_masking_groups_page_numbers() -> None:
    """Page 1 / Page 2 / Page 3 at the same y must all be removed together."""
    blocks = [
        _block(0, 810.0, "Page 1"),
        _block(1, 810.0, "Page 2"),
        _block(2, 810.0, "Page 3"),
        _block(0, 100.0, "Body text here."),
    ]
    result = remove_furniture(blocks)
    assert len(result) == 1
    assert result[0].text == "Body text here."


def test_digit_masking_in_repetition_key() -> None:
    b1 = _block(0, 810.0, "Page 1")
    b2 = _block(1, 810.0, "Page 99")
    assert _repetition_key(b1, 2.0)[0] == _repetition_key(b2, 2.0)[0] == "Page #"


# ---------------------------------------------------------------------------
# y_tol parameter
# ---------------------------------------------------------------------------

def test_y_tol_bands_distinct_positions() -> None:
    """Blocks at very different y positions must not share the same key.

    ("Title", band=10) at y=20 appears on pages 0+1 → count=2 → furniture.
    ("Title", band=405) at y=810 appears on page 0 only → count=1 → kept.
    Requires 3 pages so threshold = ceil(0.5*3)=2 (not 1).
    """
    blocks = [
        _block(0, 20.0,  "Title"),
        _block(1, 20.0,  "Title"),   # count=2 for band=10 → furniture
        _block(0, 810.0, "Title"),   # count=1 for band=405 → kept
        _block(0, 100.0, "Body A"),
        _block(1, 100.0, "Body B"),
        _block(2, 100.0, "Body C"),  # page 2 → total_pages=3, threshold=2
    ]
    result = remove_furniture(blocks)
    # The y=810 "Title" has count=1 < threshold=2 → must survive
    assert any(b.text == "Title" and b.bbox[1] == 810.0 for b in result), (
        "y=810 'Title' (count=1) was wrongly removed"
    )
    # The y=20 "Title" has count=2 >= threshold=2 → must be removed
    assert not any(b.text == "Title" and b.bbox[1] == 20.0 for b in result), (
        "y=20 'Title' (count=2) was not removed"
    )


def test_custom_y_tol_merges_nearby_blocks() -> None:
    """Large y_tol collapses nearby y positions into the same band."""
    # y0=20 and y0=28 with y_tol=20: band = round(20/20)=1, round(28/20)=1 → same
    blocks = [
        _block(0, 20.0, "Header"),
        _block(1, 28.0, "Header"),   # slightly different y → same band with tol=20
        _block(2, 22.0, "Header"),
        _block(0, 100.0, "Body."),
    ]
    result = remove_furniture(blocks, y_tol=20.0)
    assert all(b.text != "Header" for b in result), (
        "large y_tol should have merged the header variants into one furniture key"
    )


# ---------------------------------------------------------------------------
# Threshold / min_page_fraction
# ---------------------------------------------------------------------------

def test_threshold_calculation() -> None:
    """Threshold = ceil(min_page_fraction * total_pages)."""
    assert math.ceil(0.5 * 3) == 2   # default: 3-page doc needs count ≥ 2
    assert math.ceil(0.5 * 4) == 2
    assert math.ceil(0.5 * 5) == 3


def test_block_at_threshold_is_furniture() -> None:
    """A key appearing on exactly ceil(fraction*total) pages is furniture."""
    # 4 pages, fraction=0.5 → threshold=2; key on pages 0+1 (count=2) → furniture
    blocks = [
        _block(0, 20.0, "Header"),
        _block(1, 20.0, "Header"),   # count=2 == threshold → furniture
        _block(0, 100.0, "Body0"),
        _block(1, 100.0, "Body1"),
        _block(2, 100.0, "Body2"),
        _block(3, 100.0, "Body3"),
    ]
    result = remove_furniture(blocks, min_page_fraction=0.5)
    assert all(b.text != "Header" for b in result)


def test_block_below_threshold_is_kept() -> None:
    """A key one page short of threshold must be kept."""
    # 4 pages, fraction=0.5 → threshold=2; key on only page 0 (count=1) → kept
    blocks = [
        _block(0, 20.0, "OnceHeader"),
        _block(0, 100.0, "Body0"),
        _block(1, 100.0, "Body1"),
        _block(2, 100.0, "Body2"),
        _block(3, 100.0, "Body3"),
    ]
    result = remove_furniture(blocks, min_page_fraction=0.5)
    assert any(b.text == "OnceHeader" for b in result)


def test_high_fraction_keeps_almost_everything() -> None:
    """min_page_fraction=1.0 only removes blocks on EVERY page."""
    blocks = [
        _block(0, 20.0, "Always"),
        _block(1, 20.0, "Always"),
        _block(2, 20.0, "Always"),
        _block(0, 810.0, "Sometimes"),   # only page 0 → kept
        _block(0, 100.0, "Body0"),
        _block(1, 100.0, "Body1"),
        _block(2, 100.0, "Body2"),
    ]
    result = remove_furniture(blocks, min_page_fraction=1.0)
    result_texts = [b.text for b in result]
    assert "Always" not in result_texts
    assert "Sometimes" in result_texts


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_empty_input() -> None:
    assert remove_furniture([]) == []


def test_single_page_short_circuit_keeps_blocks() -> None:
    """1- and 2-page docs skip furniture detection entirely (A1 fix).

    Pre-fix: ``ceil(0.5 * 1) = 1`` classified every block as furniture and
    a one-page doc emitted zero chunks.  Post-fix: ``remove_furniture``
    short-circuits when ``total_pages < 3`` because the threshold is no
    longer statistically meaningful, returning every input block unchanged.
    """
    one_page = [_block(0, 20.0, "Only block")]
    assert remove_furniture(one_page) == one_page

    two_pages = [
        _block(0, 20.0, "Header"),
        _block(0, 100.0, "Body 0"),
        _block(1, 20.0, "Header"),
        _block(1, 100.0, "Body 1"),
    ]
    assert remove_furniture(two_pages) == two_pages


def test_all_unique_blocks_kept() -> None:
    """If every block has a unique key no furniture is detected."""
    blocks = [_block(p, float(p * 100), f"Unique text {p}") for p in range(3)]
    result = remove_furniture(blocks)
    assert len(result) == len(blocks)
