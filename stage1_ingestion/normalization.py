"""Normalize extracted block text for reliable downstream comparison.

The four steps must run in the order shown; each step builds on the output of
the previous one.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import replace as dc_replace

from stage1_ingestion.models import Block

# ---------------------------------------------------------------------------
# Step 3: typographic-character translate table.
# NFKC leaves these characters unchanged, so we handle them separately.
#
#   U+201C  "   LEFT DOUBLE QUOTATION MARK   →  " (U+0022)
#   U+201D  "   RIGHT DOUBLE QUOTATION MARK  →  " (U+0022)
#   U+2018  '   LEFT SINGLE QUOTATION MARK   →  ' (U+0027)
#   U+2019  '   RIGHT SINGLE QUOTATION MARK  →  ' (U+0027)
#   U+2013  –   EN DASH                      →  - (U+002D)
#   U+2014  —   EM DASH                      →  - (U+002D)
#   U+2015  ―   HORIZONTAL BAR               →  - (U+002D)
#
# En dash and em dash both collapse to a plain hyphen-minus so that variant
# punctuation does not create false differences between document versions.
# ---------------------------------------------------------------------------
_QUOTE_DASH_TABLE = str.maketrans({
    "“": '"',
    "”": '"',
    "‘": "'",
    "’": "'",
    "–": "-",
    "—": "-",
    "―": "-",
})

# ---------------------------------------------------------------------------
# Step 2: line-break dehyphenation.
#
# Pattern: <word-run> "-" <optional spaces/tabs> "\n" <optional spaces/tabs>
#          <word-run>
#
# Strategy:
#   * If the LEFT word is a known compound prefix (e.g. "well", "e",
#     "patient") OR the RIGHT word is a known compound suffix (e.g.
#     "known", "mail", "centric"), the hyphen was a literal compound
#     hyphen that wrapped at end of line — keep it.  "well-\nknown" →
#     "well-known".
#   * Otherwise the hyphen was a typesetter-inserted soft hyphen at the
#     end of a line and the word should be rejoined WITHOUT it.
#     "inter-\nnational" → "international".
#
# [ \t]* (not \s*) is deliberate: we only absorb spaces/tabs on the same
# side of the newline, never crossing the line boundary a second time.
# Plain hyphens not followed by a newline (e.g. "state-of-the-art") are
# untouched.
# ---------------------------------------------------------------------------
_DEHYPHEN_RE = re.compile(r"(\w+)-[ \t]*\n[ \t]*(\w+)")

# Heuristic compound-part lookups.  Kept deliberately small so a wrong
# entry is cheap to spot in review.  Lower-case keys.
_COMPOUND_PREFIXES: frozenset[str] = frozenset({
    # Single-letter / very short prefixes (e-mail, x-ray, t-shirt, …)
    "e", "x", "t", "u",
    # Two-letter Latin/Greek prefixes
    "co", "re", "de", "un", "in", "bi", "tri", "ex",
    # Common adjectival / negation prefixes
    "non", "pre", "post", "self", "anti", "multi", "semi",
    "near", "far", "high", "low", "long", "short", "deep",
    # Common descriptive prefixes seen in real corpora
    "well", "ill", "real", "zero", "full", "half", "open",
    "state", "patient", "user", "data", "task",
})

_COMPOUND_SUFFIXES: frozenset[str] = frozenset({
    # Single-letter / very short suffixes (vitamin-A, page-1, …)
    # left empty deliberately — too ambiguous
    "known", "mail", "ray", "shirt", "author", "shot", "form",
    "centric", "based", "free", "level", "wise", "like",
    "of", "in", "out", "up", "down", "off", "on",
    "time", "art", "term", "world", "hand", "made",
    "specific", "driven", "oriented", "aware",
    "scale", "scaled", "side", "step", "rich", "rate",
})


def _dehyphen_substitute(match: re.Match) -> str:
    """Return the rejoined word for one dehyphenation match.

    Drops the hyphen by default; keeps it when:
      * the left fragment is immediately preceded by another hyphen, i.e. the
        wrap fell inside a multi-part hyphenated compound such as
        "hub-and-\\nspoke" or "state-of-the-\\nart" — dropping it would both
        corrupt the compound and, worse, make the result depend on where the
        line happened to wrap (the same text wrapped elsewhere keeps the
        hyphen), breaking cross-version chunk/hash stability; or
      * either half matches the compound-prefix / -suffix tables.
    """
    left, right = match.group(1), match.group(2)
    start = match.start(1)
    preceded_by_hyphen = start > 0 and match.string[start - 1] == "-"
    if (
        preceded_by_hyphen
        or left.lower() in _COMPOUND_PREFIXES
        or right.lower() in _COMPOUND_SUFFIXES
    ):
        return f"{left}-{right}"
    return f"{left}{right}"


def normalize_text(text: str) -> str:
    """Apply the four-step normalization pipeline and return the result.

    Steps (order is significant):
    1. ``unicodedata.normalize("NFKC", text)`` — folds compatibility variants:
       ligatures (ﬁ→fi), full-width letters (Ａ→A), superscripts, fractions, etc.
    2. Line-break dehyphenation — removes soft hyphens inserted by the
       typesetter at line ends: ``word-\\nrest`` → ``wordrest``.
       Runs BEFORE whitespace collapse so the newline is still present.
    3. Typographic-character folding — curly quotes to straight quotes;
       en/em/horizontal-bar dashes to ASCII hyphen-minus (see table above).
    4. Whitespace collapse — every run of whitespace (spaces, tabs, newlines,
       form-feeds, etc.) becomes a single ASCII space; leading/trailing
       whitespace is stripped.

    The function is idempotent: ``normalize_text(normalize_text(x)) ==
    normalize_text(x)`` for all inputs.
    """
    # 1. NFKC compatibility normalization
    text = unicodedata.normalize("NFKC", text)
    # 2. Line-break dehyphenation (must precede whitespace collapse).
    #    Uses a function-based substitution so the join decision can
    #    inspect both halves; see _dehyphen_substitute.
    text = _DEHYPHEN_RE.sub(_dehyphen_substitute, text)
    # 3. Typographic character folding
    text = text.translate(_QUOTE_DASH_TABLE)
    # 4. Collapse all whitespace runs to a single space and strip ends
    text = " ".join(text.split())
    return text


def normalize_blocks(blocks: list[Block]) -> list[Block]:
    """Return a new list of :class:`~stage1_ingestion.models.Block` objects with
    normalized text; all other fields are preserved unchanged.

    Args:
        blocks: Blocks after furniture removal.

    Returns:
        New list with new Block instances (input list and objects are not
        mutated).
    """
    return [dc_replace(b, text=normalize_text(b.text)) for b in blocks]
