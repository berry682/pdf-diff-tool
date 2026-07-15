"""Tag blocks with section headings using heuristic classification.

Run this stage after normalization on ordered, normalized blocks.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import replace as dc_replace

from stage1_ingestion.models import Block

# ---------------------------------------------------------------------------
# Heuristic heading patterns.
# Numbered headings like "1.", "2.3", "10.1.2" followed by at least one
# non-whitespace character are a strong signal regardless of font size.
# This regex is intentionally simple and heuristic.
# ---------------------------------------------------------------------------
_NUMBERED_HEADING_RE = re.compile(r"^\d+(\.\d+)*\s+\S")

# Real-corpus calibration: even a numbered prefix can match a full paragraph
# that happens to start "5.11 Executing queries from Java …".  Anything past
# this length is treated as body text regardless of the prefix.
_MAX_NUMBERED_HEADING_CHARS = 80
# Same length cap protects the short-bold rule from picking up emphasized
# body sentences.
_MAX_SHORT_BOLD_CHARS = 80
# A real heading carries at least a few letters.  This filters out exam
# question numbers ("1", "2"), point-value markers ("5 pt."), and table
# cells ("95.0", "0.42 %") that would otherwise be promoted to headings by
# the short-bold or numbered-prefix rules.
_MIN_ALPHA_CHARS = 3


def tag_sections(
    blocks: list[Block],
    *,
    heading_size_ratio: float = 1.15,
) -> list[Block]:
    """Return new blocks with ``is_heading`` and ``section_path`` populated.

    A block is treated as a heading when (a) it carries at least
    ``_MIN_ALPHA_CHARS`` letters — so single digits, numeric table cells,
    and unit markers like "5 pt." are rejected up front — AND (b) at least
    one of the positive signals fires:

    * ``font_size >= body_size * heading_size_ratio`` (size-based),
    * ``len(text) <= _MAX_SHORT_BOLD_CHARS`` AND ``is_bold`` AND
      ``font_size > body_size`` (short bold line, must out-size the
      median body to rule out bold-for-emphasis runs), or
    * ``len(text) <= _MAX_NUMBERED_HEADING_CHARS`` AND text matches
      ``^\\d+(\\.\\d+)*\\s+\\S`` (numbered-heading pattern with a length
      cap so a paragraph starting "5.11 Executing …" is not promoted).

    A LIFO stack of ``(heading_text, font_size)`` pairs tracks nesting.
    Larger font sizes occupy lower (outer) positions.  On each heading block:

    1. Pop all stack entries whose ``font_size <= current heading font_size``
       (they are at the same or lower level).
    2. Compute the ancestor path from the remaining stack.
    3. Push the new heading.

    ``section_path`` for body blocks = tuple of all heading texts currently on
    the stack, outermost first.  Headings receive the ancestor path (the stack
    state after popping same-or-lower-level entries, before pushing self).

    Args:
        blocks: Normalized, reading-order blocks.
        heading_size_ratio: Font-size threshold relative to the median body size.

    Returns:
        New list of new :class:`~stage1_ingestion.models.Block` instances; input is
        not mutated.
    """
    if not blocks:
        return []

    body_size: float = statistics.median(b.font_size for b in blocks)

    result: list[Block] = []
    # Stack items: (heading_text, font_size); bottom = outermost/largest heading.
    stack: list[tuple[str, float]] = []

    for block in blocks:
        text = block.text
        alpha_count = sum(1 for c in text if c.isalpha())

        if alpha_count < _MIN_ALPHA_CHARS:
            # Too few letters to be structural text.  Reject without
            # consulting any positive signal.
            is_h = False
        else:
            big_font = block.font_size >= body_size * heading_size_ratio
            short_bold = (
                len(text) <= _MAX_SHORT_BOLD_CHARS
                and block.is_bold
                and block.font_size > body_size
            )
            numbered = (
                len(text) <= _MAX_NUMBERED_HEADING_CHARS
                and bool(_NUMBERED_HEADING_RE.match(text))
            )
            is_h = big_font or short_bold or numbered

        if is_h:
            # Pop same-or-lower-level entries before determining ancestry.
            while stack and stack[-1][1] <= block.font_size:
                stack.pop()
            ancestor_path = tuple(t for t, _ in stack)
            stack.append((block.text, block.font_size))
            result.append(dc_replace(block, is_heading=True, section_path=ancestor_path))
        else:
            result.append(dc_replace(block, section_path=tuple(t for t, _ in stack)))

    return result
