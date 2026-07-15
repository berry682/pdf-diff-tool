"""Word-level diff for the side-by-side ``changed`` view.

Given the two texts of a changed pair, produce two parallel lists of
:class:`Segment` — one for the original, one for the revision — where every
segment is tagged ``equal`` / ``delete`` / ``insert``.  The renderer highlights
``delete`` (original-side) and ``insert`` (revision-side) runs.

Stdlib only: :class:`difflib.SequenceMatcher` over a whitespace-preserving
tokenization, so ``"".join(seg.text for seg in segments)`` reconstructs the input
exactly (whitespace tokens are diffed too, which keeps the rejoined text faithful
and lets pure spacing changes show up).
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

# One token per run of whitespace OR run of non-whitespace.  Splitting this way
# (rather than str.split) preserves the exact spacing so segments rejoin losslessly.
_TOKEN_RE = re.compile(r"\s+|\S+")

# Segment kinds.
EQUAL = "equal"
DELETE = "delete"   # present in original, gone in revision
INSERT = "insert"   # new in revision


@dataclass
class Segment:
    """A contiguous run of text sharing one diff kind."""

    text: str
    kind: str  # EQUAL | DELETE | INSERT


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text)


def _coalesce(segments: list[Segment]) -> list[Segment]:
    """Merge adjacent segments of the same kind into one (fewer spans to render)."""
    merged: list[Segment] = []
    for seg in segments:
        if merged and merged[-1].kind == seg.kind:
            merged[-1] = Segment(merged[-1].text + seg.text, seg.kind)
        else:
            merged.append(seg)
    return merged


def word_diff(original: str, revision: str) -> tuple[list[Segment], list[Segment]]:
    """Diff *original* against *revision* at word granularity.

    Returns ``(original_segments, revision_segments)``.  The original side carries
    only ``equal``/``delete`` runs; the revision side only ``equal``/``insert``.
    """
    a, b = _tokenize(original), _tokenize(revision)
    matcher = difflib.SequenceMatcher(a=a, b=b, autojunk=False)

    orig_segs: list[Segment] = []
    rev_segs: list[Segment] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        a_text = "".join(a[i1:i2])
        b_text = "".join(b[j1:j2])
        if tag == "equal":
            orig_segs.append(Segment(a_text, EQUAL))
            rev_segs.append(Segment(b_text, EQUAL))
        elif tag == "delete":
            orig_segs.append(Segment(a_text, DELETE))
        elif tag == "insert":
            rev_segs.append(Segment(b_text, INSERT))
        elif tag == "replace":
            orig_segs.append(Segment(a_text, DELETE))
            rev_segs.append(Segment(b_text, INSERT))

    return _coalesce(orig_segs), _coalesce(rev_segs)
