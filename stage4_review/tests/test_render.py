"""HTML rendering: structure, escaping, and default unchanged-hidden state."""

from __future__ import annotations

from stage1_ingestion.models import Chunk
from stage3_adjudication.types import AdjudicationResult, Change
from stage4_review.render import render_html
from stage4_review.view import build_view


def _chunk(doc_id, index, text, section_path):
    return Chunk(doc_id=doc_id, index=index, text=text, section_path=section_path,
                 page_no=0, char_start=0, char_end=len(text), content_hash="")


def _view_with(original_text, revision_text):
    section = ("Doc", "1 S", "1.1 T")
    orig = [_chunk("orig", 0, original_text, section)]
    rev = [_chunk("rev", 0, revision_text, section)]
    res = AdjudicationResult.empty("orig", "rev", config={}, created_at="2026-01-01T00:00:00Z")
    res.changed = [Change(label="changed", source="llm", original_index=0, revision_index=0,
                          original_text=original_text, revision_text=revision_text,
                          cosine=0.5, reason="edited")]
    res.stats = {"changed": 1}
    return build_view(res, orig, rev)


def test_document_is_well_formed_and_section_counted():
    html = render_html(_view_with("alpha one", "alpha two"))
    assert html.lstrip().startswith("<!DOCTYPE html>")
    assert html.count("<section") == 1
    assert html.count("</section>") == 1
    # The unchanged toggle ships hidden by default.
    assert 'class="hide-unchanged"' in html
    assert 'CHANGED' in html or 'badge-changed' in html


def test_text_is_html_escaped():
    html = render_html(_view_with("safe original", "<script>alert(1)</script> revised"))
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html


def test_word_highlight_spans_present():
    html = render_html(_view_with("value is 40", "value is 63"))
    assert 'class="del"' in html and 'class="ins"' in html
