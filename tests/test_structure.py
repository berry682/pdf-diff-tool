"""Tests for stage1_ingestion.structure.tag_sections."""

from __future__ import annotations

from stage1_ingestion.models import Block
from stage1_ingestion.structure import tag_sections


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _block(
    text: str,
    font_size: float,
    is_bold: bool = False,
    block_no: int = 0,
) -> Block:
    return Block(
        page_no=0,
        block_no=block_no,
        bbox=(0.0, float(block_no) * 20, 400.0, float(block_no) * 20 + 18),
        text=text,
        font_size=font_size,
        is_bold=is_bold,
    )


_BODY_SIZE = 11.0
_HEAD1_SIZE = 18.0   # top-level; well above 12.5 * 1.15 = 14.375 (median of test set)
_HEAD2_SIZE = 14.0   # sub-heading; below size threshold but bold + numbered pattern


def _make_blocks() -> list[Block]:
    """Canonical four-block sequence used by most tests."""
    return [
        _block("1. Introduction", _HEAD1_SIZE, is_bold=True, block_no=0),
        _block("This is the introduction body text.", _BODY_SIZE, block_no=1),
        _block("2.1 Methods Overview", _HEAD2_SIZE, is_bold=True, block_no=2),
        _block("This describes the methods used.", _BODY_SIZE, block_no=3),
    ]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestTagSections:
    def test_headings_flagged(self) -> None:
        blocks = tag_sections(_make_blocks())
        assert blocks[0].is_heading is True
        assert blocks[2].is_heading is True

    def test_body_blocks_not_flagged_as_heading(self) -> None:
        blocks = tag_sections(_make_blocks())
        assert blocks[1].is_heading is False
        assert blocks[3].is_heading is False

    def test_top_level_heading_has_empty_section_path(self) -> None:
        blocks = tag_sections(_make_blocks())
        assert blocks[0].section_path == ()

    def test_body_after_top_level_heading(self) -> None:
        blocks = tag_sections(_make_blocks())
        assert blocks[1].section_path == ("1. Introduction",)

    def test_sub_heading_carries_ancestor_path(self) -> None:
        # "2.1 Methods Overview" is nested under "1. Introduction".
        blocks = tag_sections(_make_blocks())
        assert blocks[2].section_path == ("1. Introduction",)

    def test_body_after_sub_heading_has_nested_path(self) -> None:
        blocks = tag_sections(_make_blocks())
        assert blocks[3].section_path == ("1. Introduction", "2.1 Methods Overview")

    def test_empty_input(self) -> None:
        assert tag_sections([]) == []

    def test_short_bold_classified_as_heading(self) -> None:
        # A short bold block whose font is strictly larger than the median
        # body size becomes a heading even if it is below the size-ratio
        # threshold.  C9 hardened this rule: bold-at-body-size is no longer
        # sufficient — too many real PDFs use bold for emphasis in body
        # text and were being silently promoted to section ancestors.
        blocks = [
            _block("Summary", _BODY_SIZE + 1.0, is_bold=True, block_no=0),
            _block("Some body text follows here.", _BODY_SIZE, block_no=1),
        ]
        tagged = tag_sections(blocks)
        assert tagged[0].is_heading is True
        assert tagged[1].section_path == ("Summary",)

    def test_bold_at_body_size_is_not_heading(self) -> None:
        # C9: bold text at body size must NOT be promoted to heading.
        blocks = [
            _block("Sentence in bold for emphasis.", _BODY_SIZE,
                   is_bold=True, block_no=0),
            _block("Following body text.", _BODY_SIZE, block_no=1),
        ]
        tagged = tag_sections(blocks)
        assert tagged[0].is_heading is False
        assert tagged[1].section_path == ()

    def test_numbered_heading_regex_triggers(self) -> None:
        # Matches "^\d+(\.\d+)*\s+\S" even without size or bold cues.
        blocks = [
            _block("3.2 Background", _BODY_SIZE, is_bold=False, block_no=0),
            _block("Body under numbered heading.", _BODY_SIZE, block_no=1),
        ]
        tagged = tag_sections(blocks)
        assert tagged[0].is_heading is True
        assert tagged[1].section_path == ("3.2 Background",)

    def test_sibling_headings_reset_path(self) -> None:
        # Two headings at the same font size are siblings; Chapter B has no ancestors.
        blocks = [
            _block("Chapter A", _HEAD1_SIZE, is_bold=True, block_no=0),
            _block("Body A.", _BODY_SIZE, block_no=1),
            _block("Chapter B", _HEAD1_SIZE, is_bold=True, block_no=2),
            _block("Body B.", _BODY_SIZE, block_no=3),
        ]
        tagged = tag_sections(blocks)
        assert tagged[2].section_path == ()
        assert tagged[3].section_path == ("Chapter B",)

    def test_blocks_not_mutated(self) -> None:
        original = _make_blocks()
        snapshot = [(b.is_heading, b.section_path) for b in original]
        tag_sections(original)
        for b, (orig_heading, orig_path) in zip(original, snapshot):
            assert b.is_heading == orig_heading
            assert b.section_path == orig_path


class TestC9HeadingRejections:
    """C9 regression tests: shapes that real corpora produced as false
    positives before the heading-classifier was tightened.
    """

    def test_single_digit_not_heading(self) -> None:
        # Exam-style question number "1" appeared bold and slightly larger
        # than body, was promoted to a section ancestor.
        blocks = [
            _block("1", _HEAD2_SIZE, is_bold=True, block_no=0),
            _block("Question body text follows.", _BODY_SIZE, block_no=1),
        ]
        tagged = tag_sections(blocks)
        assert tagged[0].is_heading is False
        assert tagged[1].section_path == ()

    def test_pure_numeric_table_cell_not_heading(self) -> None:
        # "95.0" appeared as a bold table cell and was promoted.
        blocks = [
            _block("95.0", _HEAD2_SIZE, is_bold=True, block_no=0),
            _block("Body text after table.", _BODY_SIZE, block_no=1),
        ]
        tagged = tag_sections(blocks)
        assert tagged[0].is_heading is False

    def test_unit_marker_not_heading(self) -> None:
        # "5 pt." (a question-point marker) has < 3 alpha chars → reject.
        blocks = [
            _block("5 pt.", _HEAD2_SIZE, is_bold=True, block_no=0),
            _block("Body text.", _BODY_SIZE, block_no=1),
        ]
        tagged = tag_sections(blocks)
        assert tagged[0].is_heading is False

    def test_long_numbered_sentence_not_heading(self) -> None:
        # A whole paragraph beginning with "5.11 …" used to satisfy the
        # numbered-heading regex; the length cap now rejects it.
        long_para = (
            "5.11 Executing queries from Java. Jena is in essence a Java "
            "framework. The sparql command simply executes a Java program. "
            "Besides the tutorials and documentation of Jena, it may also "
            "be instructive to consult further references for SPARQL."
        )
        blocks = [
            _block(long_para, _BODY_SIZE, is_bold=True, block_no=0),
            _block("Following body block.", _BODY_SIZE, block_no=1),
        ]
        tagged = tag_sections(blocks)
        assert tagged[0].is_heading is False
        assert len(long_para) > 80  # sanity: confirms the length cap fired

    def test_short_numbered_heading_still_caught(self) -> None:
        # The length cap must NOT regress short numbered headings.
        blocks = [
            _block("5.11 Querying Remote Endpoints", _BODY_SIZE, block_no=0),
            _block("Body content.", _BODY_SIZE, block_no=1),
        ]
        tagged = tag_sections(blocks)
        assert tagged[0].is_heading is True
        assert tagged[1].section_path == ("5.11 Querying Remote Endpoints",)
