"""Tests for stage2_scoring.hash_match.match_by_hash (decision #2: multiset, instance-aware)."""

from __future__ import annotations

import hashlib

from stage1_ingestion.models import Chunk
from stage2_scoring.hash_match import match_by_hash
from stage2_scoring.types import LABEL_UNCHANGED


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _hash(text: str) -> str:
    """Mirror Stage-1 hashing: SHA-256 of the chunk text only."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _chunk(
    doc_id: str,
    index: int,
    text: str,
    section_path: tuple[str, ...] = (),
) -> Chunk:
    return Chunk(
        doc_id=doc_id,
        index=index,
        text=text,
        section_path=section_path,
        page_no=0,
        char_start=0,
        char_end=len(text),
        content_hash=_hash(text),
    )


# ---------------------------------------------------------------------------
# Identical documents -> everything matched, no residual
# ---------------------------------------------------------------------------

class TestIdenticalDocuments:
    def _docs(self):
        texts = ["Alpha paragraph.", "Beta paragraph.", "Gamma paragraph."]
        original = [_chunk("orig", i, t) for i, t in enumerate(texts)]
        revision = [_chunk("rev", i, t) for i, t in enumerate(texts)]
        return original, revision

    def test_all_matched(self) -> None:
        original, revision = self._docs()
        pairs, res_o, res_r = match_by_hash(original, revision)
        assert len(pairs) == 3
        assert res_o == []
        assert res_r == []

    def test_pairs_are_unchanged_with_hash(self) -> None:
        original, revision = self._docs()
        pairs, _, _ = match_by_hash(original, revision)
        for p in pairs:
            assert p.label == LABEL_UNCHANGED
            assert len(p.content_hash) == 64
            assert p.cosine is None and p.lexical is None

    def test_index_alignment(self) -> None:
        original, revision = self._docs()
        pairs, _, _ = match_by_hash(original, revision)
        assert [(p.original_index, p.revision_index) for p in pairs] == [(0, 0), (1, 1), (2, 2)]


# ---------------------------------------------------------------------------
# Fully disjoint documents -> nothing matched, everything residual
# ---------------------------------------------------------------------------

class TestFullyDisjoint:
    def test_all_residual(self) -> None:
        original = [_chunk("orig", 0, "Only in original A."),
                    _chunk("orig", 1, "Only in original B.")]
        revision = [_chunk("rev", 0, "Only in revision X."),
                    _chunk("rev", 1, "Only in revision Y."),
                    _chunk("rev", 2, "Only in revision Z.")]
        pairs, res_o, res_r = match_by_hash(original, revision)
        assert pairs == []
        assert [c.index for c in res_o] == [0, 1]
        assert [c.index for c in res_r] == [0, 1, 2]


# ---------------------------------------------------------------------------
# Unequal counts for one hash -> instance pairing, surplus to residual
# ---------------------------------------------------------------------------

class TestUnequalCounts:
    def _docs(self):
        dup = "Repeated boilerplate line."
        # original: three copies of dup at indices 1, 3, 5 with section paths
        # chosen so (section_path, index) order is deterministic and not equal
        # to raw index order.
        original = [
            _chunk("orig", 0, "Original unique header."),
            _chunk("orig", 1, dup, ("B",)),
            _chunk("orig", 3, dup, ("A",)),
            _chunk("orig", 5, dup, ("C",)),
        ]
        # revision: exactly one copy of dup, plus the same unique header.
        revision = [
            _chunk("rev", 0, "Original unique header."),
            _chunk("rev", 2, dup, ("Z",)),
        ]
        return original, revision, dup

    def test_one_dup_paired_two_surplus(self) -> None:
        original, revision, dup = self._docs()
        pairs, res_o, res_r = match_by_hash(original, revision)
        # header pair + exactly one dup pair = 2 pairs
        assert len(pairs) == 2
        # revision side fully consumed
        assert res_r == []
        # two surplus dup instances remain on the original side
        assert {c.index for c in res_o} == {1, 5}
        assert all(c.text == dup for c in res_o)

    def test_dup_paired_instance_is_lowest_section_index(self) -> None:
        original, revision, dup = self._docs()
        pairs, _, _ = match_by_hash(original, revision)
        dup_hash = _hash(dup)
        dup_pairs = [p for p in pairs if p.content_hash == dup_hash]
        assert len(dup_pairs) == 1
        # original dup instances sorted by (section_path, index):
        # ("A",3), ("B",1), ("C",5) -> first is index 3.
        assert dup_pairs[0].original_index == 3
        assert dup_pairs[0].revision_index == 2


# ---------------------------------------------------------------------------
# Section reorder -> still matched, order-independent
# ---------------------------------------------------------------------------

class TestSectionReorder:
    def test_reorder_still_matches(self) -> None:
        # Same three texts; revision reorders both index and section_path.
        t_a, t_b, t_c = "Section one body.", "Section two body.", "Section three body."
        original = [
            _chunk("orig", 0, t_a, ("One",)),
            _chunk("orig", 1, t_b, ("Two",)),
            _chunk("orig", 2, t_c, ("Three",)),
        ]
        revision = [
            _chunk("rev", 0, t_c, ("Three",)),
            _chunk("rev", 1, t_a, ("One",)),
            _chunk("rev", 2, t_b, ("Two",)),
        ]
        pairs, res_o, res_r = match_by_hash(original, revision)
        assert len(pairs) == 3
        assert res_o == [] and res_r == []
        # Verify text-correct alignment despite reordering.
        by_orig = {p.original_index: p.revision_index for p in pairs}
        assert by_orig == {0: 1, 1: 2, 2: 0}
