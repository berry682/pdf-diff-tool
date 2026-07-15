"""Detect and remove running furniture (headers, footers, page numbers).

A block is classified as furniture when its *repetition key* appears on at
least ``ceil(min_page_fraction * total_pages)`` distinct pages.

Repetition key
--------------
``(masked_text, y_band)`` where

* ``masked_text`` = ``block.text.strip()`` with every run of digits replaced
  by ``"#"``.  This lets "Page 1" / "Page 2" / "Page 3" all share the key
  ``"Page #"``, so changing page numbers still count as the same element.
* ``y_band`` = ``round(y0 / y_tol)`` — a coarse vertical bucket.  Blocks at a
  fixed vertical position (e.g. a running header always at y ≈ 20 pt) map to
  the same band across pages; body blocks at varying y positions produce
  distinct bands and are unaffected.

Threshold
---------
``ceil(min_page_fraction * total_pages)`` — with the default 0.5 and a 3-page
document that means ≥ 2 distinct pages.  A block seen on only one page never
reaches threshold and is always kept.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict

from stage1_ingestion.models import Block

# Matches one or more consecutive digit characters.
_DIGIT_RE = re.compile(r"\d+")


def _repetition_key(block: Block, y_tol: float) -> tuple[str, int]:
    """Compute the (masked_text, y_band) key used for furniture detection."""
    masked = _DIGIT_RE.sub("#", block.text.strip())
    y_band = round(block.bbox[1] / y_tol)
    return (masked, y_band)


def remove_furniture(
    blocks: list[Block],
    *,
    min_page_fraction: float = 0.5,
    y_tol: float = 2.0,
) -> list[Block]:
    """Return a new list with running-header / footer blocks removed.

    Args:
        blocks: Ordered blocks as produced by the reading-order stage.
        min_page_fraction: A key is furniture when it appears on at least
            ``ceil(min_page_fraction * total_pages)`` distinct pages.
        y_tol: Vertical tolerance in points; ``round(y0 / y_tol)`` forms the
            coarse y-band component of the repetition key.  Larger values make
            the band coarser (more y-jitter is absorbed).

    Returns:
        A new list containing only the non-furniture blocks, in the same order
        as *blocks*.
    """
    if not blocks:
        return []

    total_pages: int = len({b.page_no for b in blocks})
    # Repetition-based detection needs ≥ 3 pages to be meaningful: with the
    # default min_page_fraction=0.5 the ceil() rounds the threshold to 1 for
    # any 1- or 2-page document, which classifies every block as furniture
    # and wipes the chunk stream.  Skip the stage for small docs and let
    # the running header/footer leak through — that is a far smaller harm
    # than losing the entire document.
    if total_pages < 3:
        return list(blocks)

    threshold: int = math.ceil(min_page_fraction * total_pages)

    # Compute each block's repetition key once and reuse it for both the
    # page-count tally and the final filter.
    keyed = [(block, _repetition_key(block, y_tol)) for block in blocks]

    # Map each key → set of distinct page numbers it appears on.
    key_pages: dict[tuple[str, int], set[int]] = defaultdict(set)
    for block, key in keyed:
        key_pages[key].add(block.page_no)

    # Keys whose distinct-page count meets or exceeds the threshold are furniture.
    furniture_keys: set[tuple[str, int]] = {
        k for k, pages in key_pages.items() if len(pages) >= threshold
    }

    return [block for block, key in keyed if key not in furniture_keys]
