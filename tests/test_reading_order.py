"""Tests for stage1_ingestion.reading_order.order_blocks."""

from stage1_ingestion.models import Block
from stage1_ingestion.reading_order import order_blocks


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _block(page_no: int, x0: float, y0: float, text: str = "") -> Block:
    """Minimal Block factory — only page_no and bbox matter here."""
    return Block(
        page_no=page_no,
        block_no=0,
        bbox=(x0, y0, x0 + 100.0, y0 + 12.0),
        text=text or f"p{page_no} x{x0} y{y0}",
        font_size=11.0,
        is_bold=False,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_returns_new_list() -> None:
    """order_blocks must not return the same list object (pure function)."""
    blocks = [_block(0, 72.0, 100.0)]
    result = order_blocks(blocks)
    assert result is not blocks


def test_input_list_not_mutated() -> None:
    """The input list must be left in its original order."""
    b1 = _block(0, 72.0, 200.0)
    b2 = _block(0, 72.0, 100.0)
    original = [b1, b2]
    order_blocks(original)
    assert original == [b1, b2], "input list was mutated"


def test_single_page_top_to_bottom() -> None:
    """Blocks on a single page must be sorted by y0 ascending."""
    blocks = [
        _block(0, 72.0, 300.0, "bottom"),
        _block(0, 72.0, 100.0, "top"),
        _block(0, 72.0, 200.0, "middle"),
    ]
    result = order_blocks(blocks)
    assert [b.text for b in result] == ["top", "middle", "bottom"]


def test_page_order_respected() -> None:
    """Blocks from page 0 must come before blocks from page 1,
    even when page 1 blocks have smaller y0 values."""
    blocks = [
        _block(1, 72.0, 50.0, "p1-top"),
        _block(0, 72.0, 500.0, "p0-bottom"),
        _block(1, 72.0, 200.0, "p1-mid"),
        _block(0, 72.0, 100.0, "p0-top"),
    ]
    result = order_blocks(blocks)
    texts = [b.text for b in result]
    assert texts == ["p0-top", "p0-bottom", "p1-top", "p1-mid"]


def test_two_pages_full_order() -> None:
    """Combined page+y+x ordering across two pages with varied coordinates."""
    blocks = [
        _block(1, 72.0,  400.0, "p1-c"),
        _block(0, 72.0,  200.0, "p0-b"),
        _block(1, 72.0,  100.0, "p1-a"),
        _block(0, 72.0,  100.0, "p0-a"),
        _block(1, 72.0,  250.0, "p1-b"),
        _block(0, 72.0,  350.0, "p0-c"),
    ]
    result = order_blocks(blocks)
    assert [b.text for b in result] == [
        "p0-a", "p0-b", "p0-c",
        "p1-a", "p1-b", "p1-c",
    ]


def test_x0_tiebreak_same_line() -> None:
    """Two blocks with the same page_no and y0 are ordered left-to-right by x0."""
    blocks = [
        _block(0, 300.0, 100.0, "right"),
        _block(0,  72.0, 100.0, "left"),
    ]
    result = order_blocks(blocks)
    assert [b.text for b in result] == ["left", "right"]


def test_y_band_tolerance_groups_same_line() -> None:
    """Blocks within the same integer y-band (round(y0) equal) are treated as
    the same line and sorted by x0, not by raw y0."""
    # y0 = 99.6 and 100.3 both round to 100 → same band → x0 decides order
    b_left  = _block(0,  72.0, 100.3, "left")
    b_right = _block(0, 300.0,  99.6, "right")
    result = order_blocks([b_right, b_left])
    assert [b.text for b in result] == ["left", "right"]


def test_y_band_separates_different_lines() -> None:
    """Blocks in different integer y-bands stay in y order regardless of x0."""
    # y0 = 100.4 → band 100; y0 = 101.6 → band 102; lower band first
    b_upper = _block(0, 500.0, 100.4, "upper")
    b_lower = _block(0,  72.0, 101.6, "lower")
    result = order_blocks([b_lower, b_upper])
    assert [b.text for b in result] == ["upper", "lower"]


def test_stable_sort_preserves_equal_key_order() -> None:
    """Blocks with identical (page_no, round(y0), x0) keep their input order."""
    b1 = _block(0, 72.0, 100.0, "first")
    b2 = _block(0, 72.0, 100.0, "second")
    result = order_blocks([b1, b2])
    assert [b.text for b in result] == ["first", "second"]

    # Reversed input → reversed output (stability)
    result2 = order_blocks([b2, b1])
    assert [b.text for b in result2] == ["second", "first"]


def test_empty_input() -> None:
    assert order_blocks([]) == []


def test_single_block_passthrough() -> None:
    b = _block(0, 72.0, 100.0, "only")
    assert order_blocks([b]) == [b]


def test_block_objects_not_copied() -> None:
    """order_blocks returns the original Block objects, not copies."""
    b = _block(0, 72.0, 100.0, "original")
    result = order_blocks([b])
    assert result[0] is b
