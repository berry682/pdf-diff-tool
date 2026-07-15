"""Tests for stage1_ingestion.normalization."""

from dataclasses import fields

from stage1_ingestion.models import Block
from stage1_ingestion.normalization import normalize_blocks, normalize_text


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _block(text: str, **kwargs) -> Block:
    defaults = dict(
        page_no=0, block_no=0,
        bbox=(72.0, 100.0, 400.0, 112.0),
        font_size=11.0, is_bold=False,
        is_heading=True, section_path=("S1",),
    )
    defaults.update(kwargs)
    return Block(text=text, **defaults)


# ---------------------------------------------------------------------------
# Step 1 — NFKC / ligature + full-width folding
# ---------------------------------------------------------------------------

def test_fi_ligature_folded() -> None:
    assert normalize_text("ﬁle") == "file"


def test_fl_ligature_folded() -> None:
    assert normalize_text("ﬂoor") == "floor"


def test_full_width_letter_folded() -> None:
    # U+FF21 FULLWIDTH LATIN CAPITAL LETTER A
    assert normalize_text("Ａ") == "A"


def test_nfkc_superscript_folded() -> None:
    # U+00B2 SUPERSCRIPT TWO → "2"
    assert normalize_text("x²") == "x2"


# ---------------------------------------------------------------------------
# Step 2 — line-break dehyphenation
# ---------------------------------------------------------------------------

def test_dehyphenation_basic() -> None:
    assert normalize_text("inter-\nnational") == "international"


def test_dehyphenation_with_trailing_spaces() -> None:
    # Spaces between hyphen and newline must be absorbed
    assert normalize_text("inter-   \nnational") == "international"


def test_dehyphenation_with_leading_spaces() -> None:
    # Spaces after newline (indent) must be absorbed
    assert normalize_text("inter-\n   national") == "international"


def test_dehyphenation_both_sides() -> None:
    assert normalize_text("inter-  \n  national") == "international"


def test_ordinary_hyphen_preserved() -> None:
    # Hyphen NOT at a line break must survive
    assert normalize_text("state-of-the-art") == "state-of-the-art"


def test_hyphen_mid_line_preserved() -> None:
    # Hyphen within a line (followed by more text, no newline) stays
    assert normalize_text("well-known method") == "well-known method"


def test_dehyphenation_multiple_occurrences() -> None:
    text = "pro-\ncess and trans-\nport"
    assert normalize_text(text) == "process and transport"


def test_dehyphenation_runs_before_whitespace_collapse() -> None:
    # After dehyphenation, remaining newlines are collapsed in step 4.
    # If steps 2 and 4 were swapped, the newline would be gone before
    # dehyphenation could find it.
    text = "alpha-\nbeta gamma"
    result = normalize_text(text)
    assert result == "alphabeta gamma"


# ---------------------------------------------------------------------------
# Step 2 — compound-aware dehyphenation (C8 fix)
# A line-break hyphen on a known compound prefix or suffix is preserved,
# not removed, so "well-\nknown" stays "well-known".
# ---------------------------------------------------------------------------

def test_compound_prefix_well_known_preserved() -> None:
    assert normalize_text("well-\nknown") == "well-known"


def test_compound_prefix_e_mail_preserved() -> None:
    assert normalize_text("e-\nmail") == "e-mail"


def test_compound_prefix_patient_centric_preserved() -> None:
    assert normalize_text("patient-\ncentric") == "patient-centric"


def test_compound_prefix_state_of_the_art_preserved() -> None:
    # Only the line-break hyphen is relevant; trailing words come from
    # the next sentence and are untouched.
    assert normalize_text("state-\nof-the-art design") == "state-of-the-art design"


def test_compound_prefix_zero_shot_preserved() -> None:
    assert normalize_text("zero-\nshot learning") == "zero-shot learning"


def test_compound_prefix_real_time_preserved() -> None:
    assert normalize_text("real-\ntime") == "real-time"


def test_multi_hyphen_compound_preserved() -> None:
    # A line-break hyphen inside a multi-part hyphenated compound must be kept:
    # the wrap point must not change the result.  "hub-and-\nspoke" wraps inside
    # "hub-and-spoke"; dropping the hyphen ("hub-andspoke") both corrupts the
    # word and diverges from the same compound wrapped elsewhere.
    assert normalize_text("hub-and-\nspoke") == "hub-and-spoke"
    assert normalize_text("over-the-\ncounter") == "over-the-counter"


def test_non_compound_word_still_rejoined() -> None:
    # Existing regression: a hyphen wrapped mid-word with no compound
    # signal is still dropped.
    assert normalize_text("appear-\nance") == "appearance"
    assert normalize_text("inter-\nnational") == "international"
    assert normalize_text("presen-\ntation") == "presentation"


# ---------------------------------------------------------------------------
# Step 3 — typographic character folding
# ---------------------------------------------------------------------------

def test_left_double_quote_folded() -> None:
    assert normalize_text("“hello") == '"hello'


def test_right_double_quote_folded() -> None:
    assert normalize_text("hello”") == 'hello"'


def test_curly_double_quotes_round_trip() -> None:
    assert normalize_text("“quoted”") == '"quoted"'


def test_left_single_quote_folded() -> None:
    assert normalize_text("‘it’s") == "'it's"


def test_en_dash_to_hyphen() -> None:
    assert normalize_text("2020–2021") == "2020-2021"


def test_em_dash_to_hyphen() -> None:
    assert normalize_text("yes—no") == "yes-no"


def test_horizontal_bar_to_hyphen() -> None:
    assert normalize_text("a―b") == "a-b"


# ---------------------------------------------------------------------------
# Step 4 — whitespace collapse
# ---------------------------------------------------------------------------

def test_multiple_spaces_collapsed() -> None:
    assert normalize_text("foo  bar") == "foo bar"


def test_tabs_collapsed() -> None:
    assert normalize_text("foo\tbar") == "foo bar"


def test_newlines_collapsed() -> None:
    assert normalize_text("foo\nbar") == "foo bar"


def test_mixed_whitespace_collapsed() -> None:
    assert normalize_text("foo  \n\t  bar") == "foo bar"


def test_leading_trailing_stripped() -> None:
    assert normalize_text("  hello  ") == "hello"


def test_whitespace_only_returns_empty() -> None:
    assert normalize_text("   \n\t  ") == ""


def test_empty_string() -> None:
    assert normalize_text("") == ""


# ---------------------------------------------------------------------------
# Combined / ordering
# ---------------------------------------------------------------------------

def test_ligature_then_whitespace() -> None:
    # ﬁ folds in step 1; extra spaces collapse in step 4
    assert normalize_text("ﬁ  le") == "fi le"


def test_full_pipeline_sample() -> None:
    # Combines: fi-ligature, curly quotes, line-break hyphen, whitespace
    text = "The ﬁle  contains “inter-\nnational” data."
    assert normalize_text(text) == 'The file contains "international" data.'


# ---------------------------------------------------------------------------
# Idempotency
# ---------------------------------------------------------------------------

_IDEMPOTENCY_CASES = [
    "inter-\nnational",
    "ﬁle",
    "“quoted”",
    "Ａ",
    "foo  \n  bar",
    "state-of-the-art",
    "2020–2021",
    "The ﬁle  contains “inter-\nnational” data.",
    "",
    "   ",
    "plain ASCII text with no special characters",
]


def test_idempotency(case=None) -> None:
    for text in _IDEMPOTENCY_CASES:
        once = normalize_text(text)
        twice = normalize_text(once)
        assert once == twice, (
            f"normalize_text is not idempotent for input {text!r}: "
            f"first={once!r}, second={twice!r}"
        )


# ---------------------------------------------------------------------------
# normalize_blocks
# ---------------------------------------------------------------------------

def test_normalize_blocks_returns_new_list() -> None:
    blocks = [_block("ﬁle")]
    result = normalize_blocks(blocks)
    assert result is not blocks


def test_normalize_blocks_text_normalized() -> None:
    b = _block("inter-\nnational")
    result = normalize_blocks([b])
    assert result[0].text == "international"


def test_normalize_blocks_other_fields_preserved() -> None:
    b = _block("ﬁle", page_no=2, block_no=5,
               bbox=(10.0, 20.0, 300.0, 32.0),
               font_size=14.0, is_bold=True,
               is_heading=True, section_path=("Ch1", "S2"))
    result = normalize_blocks([b])
    r = result[0]
    assert r.page_no == 2
    assert r.block_no == 5
    assert r.bbox == (10.0, 20.0, 300.0, 32.0)
    assert r.font_size == 14.0
    assert r.is_bold is True
    assert r.is_heading is True
    assert r.section_path == ("Ch1", "S2")


def test_normalize_blocks_input_not_mutated() -> None:
    b = _block("ﬁle")
    original_text = b.text
    normalize_blocks([b])
    assert b.text == original_text


def test_normalize_blocks_returns_new_block_objects() -> None:
    b = _block("ﬁle")
    result = normalize_blocks([b])
    assert result[0] is not b


def test_normalize_blocks_empty() -> None:
    assert normalize_blocks([]) == []


def test_normalize_blocks_all_fields_covered() -> None:
    """Ensure every Block field is either normalized (text) or preserved."""
    b = _block("ﬁle", page_no=1, block_no=3,
               bbox=(5.0, 10.0, 200.0, 22.0),
               font_size=12.0, is_bold=False,
               is_heading=False, section_path=())
    result = normalize_blocks([b])[0]
    field_names = {f.name for f in fields(Block)}
    for name in field_names - {"text"}:
        assert getattr(result, name) == getattr(b, name), (
            f"field '{name}' was not preserved by normalize_blocks"
        )
