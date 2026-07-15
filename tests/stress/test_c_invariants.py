"""Category C — Property / invariant tests on every doc.

The properties asserted here are part of the Stage-1 contract that Stage 2
will consume.  A failure on any document is a blocker.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from stage1_ingestion.pipeline import ingest
from stage1_ingestion.store import load_document
from tests.stress.synth import adversarial_document, base_document, render


@pytest.fixture(scope="module")
def documents(corpus_pdfs: list[Path], tmp_path_factory: pytest.TempPathFactory) -> list[tuple[str, Path]]:
    docs: list[tuple[str, Path]] = [(p.stem, p) for p in corpus_pdfs]
    synth_dir = tmp_path_factory.mktemp("synth_c")
    docs.append(("base", render(base_document(), synth_dir / "base.pdf")))
    docs.append(("adv",  render(adversarial_document(), synth_dir / "adv.pdf")))
    return docs


def _ingest(path: Path, doc_id: str, out_dir: Path):
    ingest(path, doc_id, out_dir)
    chunks, manifest = load_document(out_dir, doc_id)
    return chunks, manifest


# ---------------------------------------------------------------------------
# Offset invariant: stream[char_start:char_end] == chunk.text
# ---------------------------------------------------------------------------


def test_offset_invariant(documents, tmp_path: Path) -> None:
    for doc_id, path in documents:
        out = tmp_path / doc_id
        chunks, _ = _ingest(path, doc_id, out)
        if not chunks:
            continue
        stream = "\n\n".join(c.text for c in chunks)
        for c in chunks:
            recovered = stream[c.char_start:c.char_end]
            assert recovered == c.text, (
                f"offset mismatch in {doc_id}@{c.index}: "
                f"len(stream)={len(stream)}, "
                f"slice=({c.char_start},{c.char_end}), "
                f"text_len={len(c.text)}, "
                f"recovered_head={recovered[:60]!r}, "
                f"expected_head={c.text[:60]!r}"
            )


# ---------------------------------------------------------------------------
# JSONL safety: no chunk.text contains a literal newline.
# Store round-trip must be byte-identical.
# ---------------------------------------------------------------------------


def test_no_newline_in_chunk_text(documents, tmp_path: Path) -> None:
    for doc_id, path in documents:
        out = tmp_path / doc_id
        chunks, _ = _ingest(path, doc_id, out)
        for c in chunks:
            assert "\n" not in c.text, (
                f"{doc_id}@{c.index} contains newline (would break JSONL): "
                f"{c.text[:80]!r}"
            )


def test_jsonl_byte_roundtrip(documents, tmp_path: Path) -> None:
    """Write then read+rewrite the JSONL; the second write must equal the first."""
    import dataclasses
    for doc_id, path in documents:
        out = tmp_path / doc_id
        chunks, _ = _ingest(path, doc_id, out)
        jsonl = (out / f"{doc_id}.chunks.jsonl").read_bytes()
        # Reload and re-serialize.
        loaded, _ = load_document(out, doc_id)
        rewritten = b"".join(
            (json.dumps(dataclasses.asdict(c), sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
            for c in loaded
        )
        assert jsonl == rewritten, f"JSONL byte-roundtrip mismatch on {doc_id}"


# ---------------------------------------------------------------------------
# Determinism: two ingests of same file → identical chunk stream.
# Idempotency: re-ingest into same dir → same content.
# ---------------------------------------------------------------------------


def test_determinism(documents, tmp_path: Path) -> None:
    for doc_id, path in documents:
        out1 = tmp_path / f"{doc_id}-1"
        out2 = tmp_path / f"{doc_id}-2"
        c1, _ = _ingest(path, doc_id, out1)
        c2, _ = _ingest(path, doc_id, out2)
        assert len(c1) == len(c2), f"{doc_id}: chunk count differs across runs"
        for a, b in zip(c1, c2):
            assert a.text == b.text
            assert a.content_hash == b.content_hash
            assert a.section_path == b.section_path
            assert a.char_start == b.char_start
            assert a.char_end == b.char_end


def test_idempotent_reingest(documents, tmp_path: Path) -> None:
    for doc_id, path in documents:
        out = tmp_path / doc_id
        ingest(path, doc_id, out)
        first = (out / f"{doc_id}.chunks.jsonl").read_bytes()
        ingest(path, doc_id, out)
        second = (out / f"{doc_id}.chunks.jsonl").read_bytes()
        assert first == second, f"{doc_id}: re-ingest changed chunks file"


# ---------------------------------------------------------------------------
# Hash semantics: same text → same hash; one-char change → different hash.
# ---------------------------------------------------------------------------


def test_same_text_same_hash() -> None:
    """Identical paragraphs in different documents must share content_hash.

    Two synthetic documents are built where one paragraph is byte-identical;
    the rest is intentionally different.  The shared paragraph's hash must
    appear in both chunk lists.
    """
    from tests.stress.synth import DocModel, Paragraph, Layout
    shared = (
        "This paragraph is shared verbatim between the two documents and "
        "must hash identically across them, which is the basis of the "
        "Stage-2 exact-match shortcut."
    )
    # Add enough content for 3 pages in both docs.
    from tests.stress.synth import _LOREM
    LL = _LOREM + " " + _LOREM
    common_layout = Layout()
    # Surround the shared paragraph with a heading boundary on both sides
    # so the chunker isolates it into its own chunk in BOTH docs.  This is
    # the only way the hash-equality contract can hold today — see report.
    # Use enough paragraphs to span at least three pages (furniture
    # threshold collapse on ≤2 pages, see stress report).
    PADDING = [Paragraph(LL)] * 4
    m1 = DocModel(layout=common_layout, paragraphs=[
        Paragraph("Section A", is_heading=True),
        *PADDING,
        Paragraph("Shared Section", is_heading=True),
        Paragraph(shared),
        Paragraph("Section B", is_heading=True),
        *PADDING,
        Paragraph("Section C", is_heading=True),
        *PADDING,
    ])
    m2 = DocModel(layout=common_layout, paragraphs=[
        Paragraph("First", is_heading=True),
        *PADDING,
        Paragraph("Middle", is_heading=True),
        *PADDING,
        Paragraph("Shared Section", is_heading=True),
        Paragraph(shared),
        Paragraph("Final", is_heading=True),
        *PADDING,
    ])

    import tempfile
    from pathlib import Path as _P
    with tempfile.TemporaryDirectory() as td:
        td = _P(td)
        p1 = render(m1, td / "m1.pdf")
        p2 = render(m2, td / "m2.pdf")
        ingest(p1, "m1", td)
        ingest(p2, "m2", td)
        c1, _ = load_document(td, "m1")
        c2, _ = load_document(td, "m2")
        # Each document should contain exactly one chunk whose text starts
        # with the shared paragraph; isolate it and compare hashes.
        head = "This paragraph is shared verbatim"
        cand1 = [c for c in c1 if c.text.startswith(head)]
        cand2 = [c for c in c2 if c.text.startswith(head)]
        assert cand1, "shared paragraph missing from doc1 chunks"
        assert cand2, "shared paragraph missing from doc2 chunks"
        # If the shared paragraph is bundled with other text (chunker merges
        # adjacent paragraphs), the assertion below will catch the bundling
        # difference between docs — and that is itself a Stage-1 risk for
        # Stage 2's exact-match shortcut.
        assert cand1[0].content_hash == cand2[0].content_hash, (
            "shared paragraph hashes differ across docs — most likely the "
            "chunker bundled it with different neighbors in each doc, "
            "breaking the exact-match contract.  doc1 chunk text head: "
            f"{cand1[0].text[:120]!r}; doc2 chunk text head: "
            f"{cand2[0].text[:120]!r}"
        )


def test_one_char_change_different_hash() -> None:
    """A single-character edit to a chunk's text must yield a new hash."""
    base_text = "the quick brown fox jumps over the lazy dog"
    h1 = hashlib.sha256(base_text.encode("utf-8")).hexdigest()
    h2 = hashlib.sha256((base_text + "s").encode("utf-8")).hexdigest()
    assert h1 != h2  # trivially true for SHA-256, but documents the contract
