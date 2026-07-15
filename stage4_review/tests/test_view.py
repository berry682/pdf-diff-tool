"""View-model assembly: section grouping, reading order, text hydration."""

from __future__ import annotations

import pytest

from stage1_ingestion.models import Chunk
from stage3_adjudication.types import AdjudicationResult, Change
from stage4_review.view import build_view


def _chunk(doc_id, index, text, section_path, content_hash=""):
    return Chunk(
        doc_id=doc_id, index=index, text=text, section_path=section_path,
        page_no=0, char_start=0, char_end=len(text), content_hash=content_hash,
    )


@pytest.fixture
def stores():
    original = [
        _chunk("orig", 0, "Title page orig", ("Doc",)),
        _chunk("orig", 1, "Original para A", ("Doc", "1 Intro", "1.1 A")),
        _chunk("orig", 2, "Shared para", ("Doc", "2 Body", "2.1 B"), "hs"),
        _chunk("orig", 3, "Only in original", ("Doc", "3 Gone", "3.1 G")),
    ]
    revision = [
        _chunk("rev", 0, "Title page rev", ("Doc",)),
        _chunk("rev", 1, "Revised para A", ("Doc", "1 Intro", "1.1 A")),
        _chunk("rev", 2, "Shared para", ("Doc", "2 Body", "2.1 B"), "hs"),
        _chunk("rev", 3, "Brand new para", ("Doc", "4 New", "4.1 N")),
    ]
    return original, revision


@pytest.fixture
def result():
    res = AdjudicationResult.empty("orig", "rev", config={}, created_at="2026-01-01T00:00:00Z")
    res.changed = [Change(label="changed", source="llm", original_index=1, revision_index=1,
                          original_text="Original para A", revision_text="Revised para A",
                          cosine=0.9, reason="reworded")]
    # Hash-unchanged carries NO text — must be hydrated from the store.
    res.unchanged = [Change(label="unchanged", source="hash",
                            original_index=2, revision_index=2)]
    res.added = [Change(label="added", source="llm", revision_index=3,
                        revision_text="Brand new para", reason="new")]
    res.removed = [Change(label="removed", source="scoring", original_index=3,
                          original_text="Only in original")]
    res.stats = {"changed": 1, "added": 1, "removed": 1, "unchanged": 1}
    return res


def test_sections_are_in_document_reading_order(result, stores):
    view = build_view(result, *stores)
    headings = [s.heading for s in view.sections]
    # changed@rev1, unchanged@rev2, removed@orig3, added@rev3 (removed sorts before
    # added on the tie because "3 Gone" < "4 New").
    assert headings == ["1.1 A", "2.1 B", "3.1 G", "4.1 N"]


def test_hash_unchanged_text_is_hydrated_from_store(result, stores):
    view = build_view(result, *stores)
    unchanged_section = next(s for s in view.sections if s.heading == "2.1 B")
    item = unchanged_section.items[0]
    assert item.label == "unchanged"
    assert item.revision_text == "Shared para"
    assert item.original_text == "Shared para"


def test_changed_item_gets_word_segments(result, stores):
    view = build_view(result, *stores)
    section = next(s for s in view.sections if s.heading == "1.1 A")
    item = section.items[0]
    assert item.original_segments is not None
    assert item.revision_segments is not None
    assert "".join(seg.text for seg in item.revision_segments) == "Revised para A"


def test_counts_and_breadcrumb(result, stores):
    view = build_view(result, *stores)
    assert view.total_counts == {"changed": 1, "unchanged": 1, "added": 1, "removed": 1}
    assert view.doc_title == "Doc"
    section = next(s for s in view.sections if s.heading == "1.1 A")
    assert section.breadcrumb == ("1 Intro",)
    assert section.changed_count == 1
    unchanged_section = next(s for s in view.sections if s.heading == "2.1 B")
    assert unchanged_section.changed_count == 0
