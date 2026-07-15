"""Sort extracted blocks into reading order for single-column documents.

For single-column text, reading order is simply top-to-bottom within each
page.  The sort key is (page_no, y_band, x0) where y_band = round(y0).
Rounding y0 to the nearest integer collapses sub-pixel jitter so that
fragments rendered on the same baseline end up in the same band; x0 then
breaks ties left-to-right within that band.

The sort is stable, so blocks that compare equal on all three keys retain
their original relative order (i.e. PyMuPDF's original block_no order).
"""

from __future__ import annotations

from stage1_ingestion.models import Block


def order_blocks(blocks: list[Block]) -> list[Block]:
    """Return a new list of *blocks* sorted into reading order.

    Sort key: ``(page_no, round(bbox.y0), bbox.x0)``

    Args:
        blocks: Blocks as returned by :func:`stage1_ingestion.extraction.extract_blocks`.
            The input list is not modified.

    Returns:
        A new list containing the same :class:`~stage1_ingestion.models.Block` objects
        in reading order.
    """
    return sorted(blocks, key=lambda b: (b.page_no, round(b.bbox[1]), b.bbox[0]))
