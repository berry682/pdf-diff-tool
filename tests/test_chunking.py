"""Tests for stage1_ingestion.chunking.chunk_paragraphs."""

from __future__ import annotations

from stage1_ingestion.chunking import chunk_paragraphs
from stage1_ingestion.models import Block


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _block(
    text: str,
    page_no: int,
    y0: float,
    y1: float,
    section_path: tuple[str, ...] = (),
    is_heading: bool = False,
    block_no: int = 0,
) -> Block:
    return Block(
        page_no=page_no,
        block_no=block_no,
        bbox=(0.0, y0, 400.0, y1),
        text=text,
        font_size=11.0,
        is_bold=False,
        is_heading=is_heading,
        section_path=section_path,
    )


_SEC = ("Introduction",)

# ---------------------------------------------------------------------------
# Canonical four-block sequence:
#   heading | line A | line B (gap=4, merge) | para C (gap=25, new para)
#
# Page-0 body blocks: y=[25-43], [47-65], [90-108]
#   gaps: [4, 25]  →  median=14.5  →  threshold=1.5*14.5=21.75
#   4  < 21.75 → A+B merge
#   25 > 21.75 → C is separate
# ---------------------------------------------------------------------------

def _make_blocks() -> list[Block]:
    return [
        _block("Introduction",       page_no=0, y0=0,  y1=20,  is_heading=True, block_no=0),
        _block("First line",         page_no=0, y0=25, y1=43,  section_path=_SEC, block_no=1),
        _block("second line",        page_no=0, y0=47, y1=65,  section_path=_SEC, block_no=2),
        _block("Separate paragraph.", page_no=0, y0=90, y1=108, section_path=_SEC, block_no=3),
    ]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestChunkParagraphs:
    def test_paragraph_count(self) -> None:
        assert len(chunk_paragraphs(_make_blocks(), "doc1")) == 2

    def test_headings_not_emitted(self) -> None:
        blocks = [_block("H", 0, 0, 18, is_heading=True, block_no=0)]
        assert chunk_paragraphs(blocks, "doc1") == []

    def test_merged_paragraph_text(self) -> None:
        chunks = chunk_paragraphs(_make_blocks(), "doc1")
        assert chunks[0].text == "First line second line"

    def test_separate_paragraph_text(self) -> None:
        chunks = chunk_paragraphs(_make_blocks(), "doc1")
        assert chunks[1].text == "Separate paragraph."

    def test_section_path_from_first_block(self) -> None:
        chunks = chunk_paragraphs(_make_blocks(), "doc1")
        assert chunks[0].section_path == _SEC
        assert chunks[1].section_path == _SEC

    def test_page_no_from_first_block(self) -> None:
        chunks = chunk_paragraphs(_make_blocks(), "doc1")
        assert chunks[0].page_no == 0
        assert chunks[1].page_no == 0

    def test_chunk_index_ordinal(self) -> None:
        chunks = chunk_paragraphs(_make_blocks(), "doc1")
        assert [c.index for c in chunks] == [0, 1]

    def test_content_hash_empty(self) -> None:
        for chunk in chunk_paragraphs(_make_blocks(), "doc1"):
            assert chunk.content_hash == ""

    def test_doc_id_propagated(self) -> None:
        chunks = chunk_paragraphs(_make_blocks(), "my-doc")
        assert all(c.doc_id == "my-doc" for c in chunks)

    def test_empty_input(self) -> None:
        assert chunk_paragraphs([], "doc1") == []

    def test_char_offsets_reconstruct_stream(self) -> None:
        chunks = chunk_paragraphs(_make_blocks(), "doc1")
        stream = "\n\n".join(c.text for c in chunks)
        for chunk in chunks:
            assert stream[chunk.char_start:chunk.char_end] == chunk.text


class TestCrossPage:
    def test_merge_when_no_sentence_final(self) -> None:
        # "continuing" does not end with .?!: → blocks merge across the page turn.
        blocks = [
            _block("Text continuing",      page_no=0, y0=100, y1=118, section_path=_SEC, block_no=0),
            _block("on the next page.",    page_no=1, y0=20,  y1=38,  section_path=_SEC, block_no=1),
        ]
        chunks = chunk_paragraphs(blocks, "doc1")
        assert len(chunks) == 1
        assert chunks[0].text == "Text continuing on the next page."

    def test_merge_across_page_ignores_sentence_final(self) -> None:
        # Sentence-final punctuation must NOT block a cross-page merge: most page
        # breaks land just after a sentence, and blocking here split byte-identical
        # text differently depending only on where the page break fell (unstable
        # chunk boundaries / content hashes across re-pagination).  Same section →
        # continue the paragraph.
        blocks = [
            _block("Ends with period.",    page_no=0, y0=100, y1=118, section_path=_SEC, block_no=0),
            _block("Continues here.",      page_no=1, y0=20,  y1=38,  section_path=_SEC, block_no=1),
        ]
        chunks = chunk_paragraphs(blocks, "doc1")
        assert len(chunks) == 1
        assert chunks[0].text == "Ends with period. Continues here."

    def test_no_merge_across_section_change(self) -> None:
        # A page turn into a different section must NOT merge, even when
        # merge_across_pages is on.
        blocks = [
            _block("Tail of section one.", page_no=0, y0=100, y1=118, section_path=("One",), block_no=0),
            _block("Head of section two.", page_no=1, y0=20,  y1=38,  section_path=("Two",), block_no=1),
        ]
        chunks = chunk_paragraphs(blocks, "doc1")
        assert len(chunks) == 2

    def test_no_merge_when_disabled(self) -> None:
        blocks = [
            _block("Text continuing",      page_no=0, y0=100, y1=118, section_path=_SEC, block_no=0),
            _block("on the next page.",    page_no=1, y0=20,  y1=38,  section_path=_SEC, block_no=1),
        ]
        chunks = chunk_paragraphs(blocks, "doc1", merge_across_pages=False)
        assert len(chunks) == 2

    def test_cross_page_page_no_from_first_block(self) -> None:
        # A merged cross-page chunk should report the page where it starts.
        blocks = [
            _block("Text continuing",      page_no=0, y0=100, y1=118, section_path=_SEC, block_no=0),
            _block("on the next page.",    page_no=1, y0=20,  y1=38,  section_path=_SEC, block_no=1),
        ]
        chunks = chunk_paragraphs(blocks, "doc1")
        assert chunks[0].page_no == 0

    def test_cross_page_char_offsets_reconstruct_stream(self) -> None:
        # Char offsets must be valid even when there is only one merged chunk.
        blocks = [
            _block("Text continuing",      page_no=0, y0=100, y1=118, section_path=_SEC, block_no=0),
            _block("on the next page.",    page_no=1, y0=20,  y1=38,  section_path=_SEC, block_no=1),
        ]
        chunks = chunk_paragraphs(blocks, "doc1")
        stream = "\n\n".join(c.text for c in chunks)
        for chunk in chunks:
            assert stream[chunk.char_start:chunk.char_end] == chunk.text
