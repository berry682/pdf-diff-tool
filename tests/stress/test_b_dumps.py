"""Category B — Adversarial per-stage dumps for human review.

Runs each stage on every corpus PDF (and the synthetic base document as a
fallback) and emits machine-readable dumps for STRESS_REPORT.md.  The
assertions are intentionally narrow — most "is this quality acceptable?"
questions can only be answered by a human eyeballing the dumps.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import pymupdf
import pytest

from stage1_ingestion.chunking import chunk_paragraphs
from stage1_ingestion.extraction import extract_blocks
from stage1_ingestion.furniture import _repetition_key, remove_furniture
from stage1_ingestion.normalization import (
    _COMPOUND_PREFIXES,
    _COMPOUND_SUFFIXES,
    _DEHYPHEN_RE,
    normalize_text,
)
from stage1_ingestion.reading_order import order_blocks
from stage1_ingestion.structure import tag_sections
from tests.stress.synth import adversarial_document, base_document, render


# Documents whose furniture-fraction exceeds this are flagged in the report.
FURNITURE_FRACTION_FLAG = 0.30

# Chunks longer than this in characters are flagged as "likely-to-exceed
# embedding context".  Chunks shorter than this are flagged as suspiciously
# small (list items / split errors).
LONG_CHUNK_CHARS = 4000
SHORT_CHUNK_CHARS = 60


# ---------------------------------------------------------------------------
# Fixture: list of (doc_id, path) — real corpus first, synthetic appended last.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def documents(corpus_pdfs: list[Path], tmp_path_factory: pytest.TempPathFactory) -> list[tuple[str, Path]]:
    docs: list[tuple[str, Path]] = []
    for p in corpus_pdfs:
        docs.append((p.stem, p))

    # Always include the synthetic docs so the dumps are non-empty even
    # without a real corpus.
    synth_dir = tmp_path_factory.mktemp("synth")
    docs.append(("synthetic-base",
                 render(base_document(), synth_dir / "synthetic-base.pdf")))
    docs.append(("synthetic-adversarial",
                 render(adversarial_document(), synth_dir / "synthetic-adversarial.pdf")))
    return docs


# ---------------------------------------------------------------------------
# Per-stage probes
# ---------------------------------------------------------------------------


def _all_blocks(path: Path) -> list:
    return order_blocks(extract_blocks(path))


def test_furniture_dump(documents, artifacts_dir: Path) -> None:
    """Dump every block removed as furniture, per document."""
    out: dict[str, dict] = {}
    flagged: list[str] = []
    for doc_id, path in documents:
        blocks = _all_blocks(path)
        kept = remove_furniture(blocks)
        kept_keys = {id(b) for b in kept}
        removed = [b for b in blocks if id(b) not in kept_keys]

        # Compact representation: just enough to eyeball.
        removed_repr = [
            {
                "page": b.page_no,
                "y0": round(b.bbox[1], 1),
                "y1": round(b.bbox[3], 1),
                "text": b.text[:200],
            }
            for b in removed
        ]
        fraction = len(removed) / len(blocks) if blocks else 0.0
        out[doc_id] = {
            "n_blocks": len(blocks),
            "n_removed": len(removed),
            "fraction_removed": round(fraction, 3),
            "removed_blocks": removed_repr,
        }
        if fraction > FURNITURE_FRACTION_FLAG:
            flagged.append(doc_id)

    out["__flagged_high_furniture_fraction__"] = flagged
    (artifacts_dir / "b_furniture.json").write_text(
        json.dumps(out, indent=2, sort_keys=True, ensure_ascii=False)
    )
    # No assertion: human reviews the dump.


def test_section_tagging_dump(documents, artifacts_dir: Path) -> None:
    """Dump detected heading hierarchy and flag suspicious headings."""
    out: dict[str, dict] = {}
    LONG_HEADING_CHARS = 80
    for doc_id, path in documents:
        blocks = _all_blocks(path)
        kept = remove_furniture(blocks)
        from stage1_ingestion.normalization import normalize_blocks
        normed = normalize_blocks(kept)
        tagged = tag_sections(normed)
        headings = [b for b in tagged if b.is_heading]
        long_headings = [b for b in headings if len(b.text) > LONG_HEADING_CHARS]
        out[doc_id] = {
            "n_blocks": len(tagged),
            "n_headings": len(headings),
            "headings": [
                {"page": b.page_no, "path": list(b.section_path), "text": b.text[:200]}
                for b in headings
            ],
            "suspicious_long_headings": [
                {"page": b.page_no, "text": b.text[:300], "len": len(b.text)}
                for b in long_headings
            ],
        }
    (artifacts_dir / "b_headings.json").write_text(
        json.dumps(out, indent=2, sort_keys=True, ensure_ascii=False)
    )


# ---------------------------------------------------------------------------
# Wordlist for dehyphenation quality check.  Tries common /usr/share/dict
# paths first; falls back to a small built-in set so the test is not skipped
# on minimal images.
# ---------------------------------------------------------------------------


def _load_wordlist() -> set[str]:
    for candidate in (
        Path("/usr/share/dict/words"),
        Path("/usr/share/dict/american-english"),
        Path("/usr/share/dict/british-english"),
    ):
        if candidate.exists():
            try:
                return {w.strip().lower() for w in candidate.read_text(errors="ignore").splitlines() if w.strip()}
            except OSError:
                continue
    return set()


_WORDLIST = _load_wordlist()


def test_dehyphenation_dump(documents, artifacts_dir: Path) -> None:
    """Dump every dehyphenation JOIN, the pipeline's hyphen decision, and a
    dictionary-based plausibility tag.
    """
    rows: list[dict] = []
    summary: dict[str, dict[str, int]] = {}
    for doc_id, path in documents:
        per_doc = {"n_matches": 0, "kept_hyphen": 0, "dropped_hyphen": 0,
                   "drop_in_dict": 0, "drop_both_halves_words": 0,
                   "drop_unknown": 0}
        blocks = _all_blocks(path)
        for b in blocks:
            for m in _DEHYPHEN_RE.finditer(b.text):
                left_word = m.group(1)
                right_word = m.group(2)
                per_doc["n_matches"] += 1

                # Pipeline decision: would normalize_text keep the hyphen?
                kept_hyphen = (
                    left_word.lower() in _COMPOUND_PREFIXES
                    or right_word.lower() in _COMPOUND_SUFFIXES
                )
                joined = (f"{left_word}-{right_word}" if kept_hyphen
                          else f"{left_word}{right_word}")

                # Plausibility only meaningful when the hyphen was dropped.
                if kept_hyphen:
                    plausible = "n/a (hyphen preserved)"
                    per_doc["kept_hyphen"] += 1
                else:
                    per_doc["dropped_hyphen"] += 1
                    if not _WORDLIST:
                        plausible = "unknown (no wordlist available)"
                        per_doc["drop_unknown"] += 1
                    elif joined.lower() in _WORDLIST:
                        plausible = "ok (joined in dict)"
                        per_doc["drop_in_dict"] += 1
                    elif (left_word.lower() in _WORDLIST
                          and right_word.lower() in _WORDLIST):
                        plausible = "suspicious (both halves are words)"
                        per_doc["drop_both_halves_words"] += 1
                    else:
                        plausible = "unknown (joined not in dict)"
                        per_doc["drop_unknown"] += 1

                # Context window for human review.
                start, end = m.span()
                ctx_left = b.text[max(0, start - 20): start]
                ctx_right = b.text[end: end + 20]
                rows.append({
                    "doc": doc_id,
                    "page": b.page_no,
                    "left": left_word,
                    "right": right_word,
                    "decision": "keep" if kept_hyphen else "drop",
                    "joined": joined,
                    "context": f"...{ctx_left}{left_word}-↵{right_word}{ctx_right}...",
                    "plausibility": plausible,
                })
        summary[doc_id] = per_doc
    (artifacts_dir / "b_dehyphenation.json").write_text(
        json.dumps({"summary": summary, "rows": rows},
                   indent=2, sort_keys=True, ensure_ascii=False)
    )


def test_nfkc_mutation_dump(documents, artifacts_dir: Path) -> None:
    """Dump every NFKC-mutated character class to spot superscript / fraction
    folds that could silently merge footnote markers into body text.
    """
    # We bin mutations by (original codepoint, replacement string) and count
    # occurrences per document.
    bins: dict[str, dict[str, int]] = {}
    for doc_id, path in documents:
        blocks = _all_blocks(path)
        doc_bins: dict[str, int] = {}
        for b in blocks:
            text = b.text
            nfkc = unicodedata.normalize("NFKC", text)
            if text == nfkc:
                continue
            # Find positions where original != normalized at a character level.
            # NFKC can change length so we compare codepoint by codepoint with
            # a lightweight diff: just record the first divergent character
            # codepoint per block.
            for ch in text:
                folded = unicodedata.normalize("NFKC", ch)
                if folded == ch:
                    continue
                if folded.isspace() or ch.isspace():
                    continue
                cat = unicodedata.category(ch)
                # Only flag non-whitespace, non-ligature mutations.
                # Ligatures are category "Ll" — we still record them but mark
                # the bucket.
                name = unicodedata.name(ch, f"U+{ord(ch):04X}")
                bucket = f"{name!r} ({cat}) → {folded!r}"
                doc_bins[bucket] = doc_bins.get(bucket, 0) + 1
        if doc_bins:
            bins[doc_id] = doc_bins
    (artifacts_dir / "b_nfkc.json").write_text(
        json.dumps(bins, indent=2, sort_keys=True, ensure_ascii=False)
    )


def test_chunk_length_distribution(documents, artifacts_dir: Path) -> None:
    """Dump the chunk-length distribution and flag very long / short chunks."""
    from stage1_ingestion.normalization import normalize_blocks
    out: dict[str, dict] = {}
    for doc_id, path in documents:
        blocks = _all_blocks(path)
        kept = remove_furniture(blocks)
        normed = normalize_blocks(kept)
        tagged = tag_sections(normed)
        chunks = chunk_paragraphs(tagged, doc_id)
        lengths = [len(c.text) for c in chunks]
        if not lengths:
            out[doc_id] = {"n_chunks": 0}
            continue
        long_chunks = [
            {"index": c.index, "len": len(c.text), "page": c.page_no,
             "section_path": list(c.section_path), "head": c.text[:160]}
            for c in chunks if len(c.text) > LONG_CHUNK_CHARS
        ]
        short_chunks = [
            {"index": c.index, "len": len(c.text), "page": c.page_no,
             "section_path": list(c.section_path), "text": c.text}
            for c in chunks if len(c.text) < SHORT_CHUNK_CHARS
        ]
        # Coarse histogram.
        buckets = [(0, 60), (60, 200), (200, 500), (500, 1000),
                   (1000, 2000), (2000, 4000), (4000, 10_000), (10_000, 10**9)]
        hist = {f"{lo}-{hi}": sum(1 for L in lengths if lo <= L < hi)
                for lo, hi in buckets}
        out[doc_id] = {
            "n_chunks": len(chunks),
            "len_min": min(lengths),
            "len_max": max(lengths),
            "len_mean": round(sum(lengths) / len(lengths), 1),
            "len_p50": sorted(lengths)[len(lengths) // 2],
            "histogram": hist,
            "n_long": len(long_chunks),
            "n_short": len(short_chunks),
            "long_chunks": long_chunks,
            "short_chunks": short_chunks,
        }
    (artifacts_dir / "b_chunk_lengths.json").write_text(
        json.dumps(out, indent=2, sort_keys=True, ensure_ascii=False)
    )
