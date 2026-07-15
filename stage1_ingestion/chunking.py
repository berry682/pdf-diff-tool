"""Merge section-tagged blocks into paragraph-level chunks.

Input: ordered, normalized, section-tagged blocks (output of structure.tag_sections).
"""

from __future__ import annotations

import statistics

from stage1_ingestion.models import Block, Chunk


def _body_median_gaps(blocks: list[Block]) -> dict[int, float]:
    """Return the median vertical gap between consecutive body blocks per page.

    Gap = next.bbox[1] - prev.bbox[3]  (screen coords, y increases downward).
    Only positive gaps enter the median; a page with fewer than two body blocks
    gets 0.0 (caller treats this as "always merge on this page").
    """
    body_by_page: dict[int, list[Block]] = {}
    for b in blocks:
        if not b.is_heading:
            body_by_page.setdefault(b.page_no, []).append(b)

    result: dict[int, float] = {}
    for page_no, pblocks in body_by_page.items():
        gaps = [
            pblocks[i + 1].bbox[1] - pblocks[i].bbox[3]
            for i in range(len(pblocks) - 1)
        ]
        positive = [g for g in gaps if g > 0]
        result[page_no] = statistics.median(positive) if positive else 0.0
    return result


def chunk_paragraphs(
    blocks: list[Block],
    doc_id: str,
    *,
    gap_ratio: float = 1.5,
    merge_across_pages: bool = True,
) -> list[Chunk]:
    """Merge body blocks into paragraph-level :class:`~stage1_ingestion.models.Chunk` objects.

    Heading blocks are skipped — they are structural markers, not content.
    This is a deliberate design choice; to emit heading text as chunks, remove
    the ``is_heading`` guard below.

    Two consecutive body blocks are merged into one paragraph when:

    * **Same page**: their vertical gap is less than
      ``gap_ratio * median_gap_for_that_page``.
    * **Page boundary**: ``merge_across_pages`` is ``True`` AND both blocks
      belong to the same section.  A page turn carries no measurable gap, so we
      fall back to the same-page default for a normal (sub-threshold) gap —
      continue the paragraph.  We deliberately do NOT block on sentence-final
      punctuation here: most page breaks fall just after a sentence, so that
      signal split byte-identical text differently depending only on where the
      break happened to land, making chunk boundaries (and therefore content
      hashes) unstable across re-pagination of unchanged content.

    ``char_start`` / ``char_end`` are offsets into the document-level stream
    defined as ``"\\n\\n".join(chunk_texts)``, satisfying
    ``stream[char_start:char_end] == chunk.text``.

    Args:
        blocks: Ordered, normalized, section-tagged blocks.
        doc_id: Document identifier written into every :class:`~stage1_ingestion.models.Chunk`.
        gap_ratio: Vertical-gap threshold multiplier.
        merge_across_pages: Allow paragraph continuation across page turns.

    Returns:
        List of :class:`~stage1_ingestion.models.Chunk` objects in document order.
    """
    if not blocks:
        return []

    median_gaps = _body_median_gaps(blocks)

    para_blocks: list[Block] = []
    paragraphs: list[list[Block]] = []

    for block in blocks:
        if block.is_heading:
            # Headings are structural markers; skip emitting them as content.
            # Deliberate choice: easy to flip by removing this guard.
            if para_blocks:
                paragraphs.append(para_blocks)
                para_blocks = []
            continue

        if not para_blocks:
            para_blocks.append(block)
            continue

        last = para_blocks[-1]

        if last.page_no == block.page_no:
            gap = block.bbox[1] - last.bbox[3]
            median_gap = median_gaps.get(last.page_no, 0.0)
            merge = gap < gap_ratio * median_gap if median_gap > 0 else True
        else:
            merge = merge_across_pages and block.section_path == last.section_path

        if merge:
            para_blocks.append(block)
        else:
            paragraphs.append(para_blocks)
            para_blocks = [block]

    if para_blocks:
        paragraphs.append(para_blocks)

    # Build Chunk objects and compute char offsets into the "\n\n"-joined stream.
    chunks: list[Chunk] = []
    cursor = 0
    for index, pblocks in enumerate(paragraphs):
        text = " ".join(b.text for b in pblocks)
        char_start = cursor
        char_end = cursor + len(text)
        chunks.append(Chunk(
            doc_id=doc_id,
            index=index,
            text=text,
            section_path=pblocks[0].section_path,
            page_no=pblocks[0].page_no,
            char_start=char_start,
            char_end=char_end,
            content_hash="",
        ))
        cursor = char_end + 2  # advance past the "\n\n" separator

    return chunks
