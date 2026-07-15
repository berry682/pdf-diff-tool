"""Word-level diff: lossless reconstruction + correct delete/insert tagging."""

from __future__ import annotations

from stage4_review.worddiff import DELETE, EQUAL, INSERT, word_diff


def _join(segments):
    return "".join(seg.text for seg in segments)


def test_segments_reconstruct_inputs_losslessly():
    original = "the quick brown fox"
    revision = "the slow brown fox jumps"
    orig_segs, rev_segs = word_diff(original, revision)
    assert _join(orig_segs) == original
    assert _join(rev_segs) == revision


def test_replacement_marks_delete_on_left_and_insert_on_right():
    orig_segs, rev_segs = word_diff("version 2.3 final", "version 2.4 final")
    assert any(s.kind == DELETE and "2.3" in s.text for s in orig_segs)
    assert any(s.kind == INSERT and "2.4" in s.text for s in rev_segs)
    # The original side never carries inserts; the revision side never deletes.
    assert all(s.kind != INSERT for s in orig_segs)
    assert all(s.kind != DELETE for s in rev_segs)


def test_identical_text_is_all_equal():
    orig_segs, rev_segs = word_diff("no change here", "no change here")
    assert all(s.kind == EQUAL for s in orig_segs)
    assert all(s.kind == EQUAL for s in rev_segs)


def test_pure_insertion_has_no_delete():
    orig_segs, rev_segs = word_diff("a b", "a b c")
    assert all(s.kind == EQUAL for s in orig_segs)
    assert any(s.kind == INSERT for s in rev_segs)


def test_adjacent_same_kind_runs_are_coalesced():
    # "one two three" -> "" would be a single delete run, not three.
    orig_segs, _ = word_diff("one two three", "")
    assert [s.kind for s in orig_segs] == [DELETE]
