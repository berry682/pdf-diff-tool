"""Tests for stage2_scoring.lexical — lexical_ratio over whitespace-normalized tokens."""

from __future__ import annotations

from stage2_scoring.lexical import lexical_ratio


# ---------------------------------------------------------------------------
# lexical_ratio
# ---------------------------------------------------------------------------

class TestLexicalRatio:
    def test_identical_is_one(self) -> None:
        assert lexical_ratio("the quick brown fox", "the quick brown fox") == 1.0

    def test_whitespace_only_difference_is_one(self) -> None:
        # Differing spacing/newlines normalize to the same token sequence.
        assert lexical_ratio("the  quick\tbrown\nfox", "the quick brown fox") == 1.0

    def test_one_word_edit_high_but_below_one(self) -> None:
        # One token changed out of five -> high overlap, strictly < 1.0.
        ratio = lexical_ratio(
            "the quick brown fox jumps",
            "the quick brown dog jumps",
        )
        assert 0.7 <= ratio < 1.0

    def test_unrelated_text_low_ratio(self) -> None:
        ratio = lexical_ratio(
            "the quick brown fox jumps over",
            "completely unrelated sentence about databases",
        )
        assert ratio < 0.3

    def test_both_empty_is_one(self) -> None:
        assert lexical_ratio("", "   ") == 1.0

    def test_one_empty_is_zero(self) -> None:
        assert lexical_ratio("", "some words here") == 0.0

    def test_symmetric(self) -> None:
        a, b = "alpha beta gamma delta", "alpha beta epsilon delta"
        assert lexical_ratio(a, b) == lexical_ratio(b, a)
