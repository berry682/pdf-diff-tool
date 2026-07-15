"""Lexical similarity over whitespace-normalized tokens.

* The lexical ratio is ``difflib.SequenceMatcher.ratio()`` computed over
  **normalized whitespace tokens** — i.e. each side is split on runs of
  whitespace (``str.split()``) and the resulting token *sequences* are compared.
  Comparing tokens rather than raw characters makes the ratio robust to spacing
  differences and reflects word-level edits.

The ratio is carried on ``verify`` packages as a cheap, embedder-independent
signal for Stage 3; Stage 2 no longer auto-labels on it (every non-exact match
is deferred to the LLM).

Stage-1 text is already NFKC/typography-normalized, so we deliberately do *not*
lowercase or fold here — only whitespace is normalized.
"""

from __future__ import annotations

from difflib import SequenceMatcher


def _tokens(text: str) -> list[str]:
    """Split into whitespace-normalized tokens.

    ``str.split()`` with no argument collapses any run of whitespace and strips
    leading/trailing whitespace, which is exactly the normalization decision #7
    calls for.
    """
    return text.split()


def lexical_ratio(a: str, b: str) -> float:
    """Return ``SequenceMatcher.ratio()`` over the two texts' whitespace tokens.

    The result is in ``[0.0, 1.0]``: ``1.0`` means identical token sequences
    (after whitespace normalization), ``0.0`` means no shared tokens in order.
    Two empty texts compare as ``1.0`` (difflib's convention for empty inputs).
    """
    # autojunk=False keeps the ratio stable regardless of token frequency
    # (difflib's autojunk heuristic can otherwise drop "popular" tokens on long
    # inputs, which would make the ratio depend on length in surprising ways).
    return SequenceMatcher(None, _tokens(a), _tokens(b), autojunk=False).ratio()
