"""Category D — Diff-oriented invariants.

These tests are the headline for the report: they measure the noise floor
Stage 2 will inherit.  Stage 2's exact-match shortcut compares the chunk
content_hash multisets of two ingest runs; ideally a single-word edit
produces a multiset symmetric-difference of size 2 (one removed, one added).
A repagination of the same content should produce a symdiff of size 0.

Every test writes its raw numbers to tests/stress/artifacts/d_*.json so
STRESS_REPORT.md can quote them.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Iterable

import pytest

from stage1_ingestion.pipeline import ingest
from stage1_ingestion.store import load_document
from tests.stress.synth import (
    DocModel,
    Layout,
    Paragraph,
    base_document,
    edit_word,
    render,
    reorder_sections,
    vary_headers,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _hashes(model: DocModel, work: Path, doc_id: str) -> list[str]:
    """Render *model* to *work*/<doc_id>.pdf, ingest, return content hashes."""
    pdf = render(model, work / f"{doc_id}.pdf")
    out = work / f"{doc_id}_out"
    ingest(pdf, doc_id, out)
    chunks, _ = load_document(out, doc_id)
    return [c.content_hash for c in chunks]


def _multiset_symdiff(a: Iterable[str], b: Iterable[str]) -> tuple[Counter, Counter]:
    """Return (only_in_a, only_in_b) as Counters — multiset symmetric diff."""
    ca, cb = Counter(a), Counter(b)
    return (ca - cb), (cb - ca)


# ---------------------------------------------------------------------------
# Blast radius: edit one word, count multiset symdiff.
# ---------------------------------------------------------------------------


def test_blast_radius_distribution(tmp_path: Path, artifacts_dir: Path) -> None:
    """Edit one word at many positions; record the chunk-multiset symdiff size.

    A blast radius of (1, 1) means one chunk hash removed, one added — the
    ideal outcome for Stage 2.  Anything larger means the edit perturbed
    other chunks (e.g. flipped chunker decisions, shifted page breaks).
    """
    base = base_document()
    base_hashes = _hashes(base, tmp_path, "base")

    distribution: list[dict] = []

    # Enumerate edit positions: skip headings, pick a deterministic set of
    # body paragraphs.  Edit a word near the START, MIDDLE, and END of each
    # body paragraph.  Use a fixed replacement string.
    REPLACEMENT = "Zzzzzz"
    for p_idx, p in enumerate(base.paragraphs):
        if p.is_heading:
            continue
        words = p.text.split(" ")
        positions = sorted({0, len(words) // 2, max(0, len(words) - 1)})
        for w_idx in positions:
            variant = edit_word(base, p_idx, w_idx, REPLACEMENT)
            v_hashes = _hashes(variant, tmp_path, f"v_{p_idx}_{w_idx}")
            removed, added = _multiset_symdiff(base_hashes, v_hashes)
            distribution.append({
                "para_index": p_idx,
                "word_index": w_idx,
                "n_removed": sum(removed.values()),
                "n_added": sum(added.values()),
                "n_base_chunks": len(base_hashes),
                "n_variant_chunks": len(v_hashes),
            })

    artifact = {
        "n_base_chunks": len(base_hashes),
        "n_trials": len(distribution),
        "blast_radius_histogram": _histogram(
            [(d["n_removed"], d["n_added"]) for d in distribution]
        ),
        "trials": distribution,
    }
    (artifacts_dir / "d_blast_radius.json").write_text(
        json.dumps(artifact, indent=2, sort_keys=True)
    )

    # Assertion: every single-word edit must change at least 1 hash, and
    # ideally remove == added.  We do NOT assert (1, 1) because the chunker's
    # bundling behavior may legitimately mean an edit shifts more than one
    # chunk — but we want to detect ANY trial where removed != added (that
    # would indicate the chunk COUNT changed, i.e. the edit added or removed
    # a paragraph boundary).
    boundary_breakers = [d for d in distribution if d["n_removed"] != d["n_added"]]
    assert not boundary_breakers, (
        f"single-word edit changed chunk count in {len(boundary_breakers)} "
        f"trial(s): first = {boundary_breakers[0]}"
    )


def _histogram(pairs: list[tuple[int, int]]) -> dict[str, int]:
    h: dict[str, int] = {}
    for r, a in pairs:
        k = f"removed={r},added={a}"
        h[k] = h.get(k, 0) + 1
    return h


# ---------------------------------------------------------------------------
# Repagination stability: same content, different page geometry.
# ---------------------------------------------------------------------------


def test_repagination_stability(tmp_path: Path, artifacts_dir: Path) -> None:
    """Same logical content rendered at multiple page sizes / font sizes /
    margins.  The chunk-hash multiset must be IDENTICAL; divergence is
    Stage-2 noise.
    """
    base = base_document(num_sections=6, paras_per_section=3)
    base_hashes = _hashes(base, tmp_path, "rep_base")
    base_ms = Counter(base_hashes)

    variants: list[dict] = []

    def _try(name: str, layout: Layout) -> None:
        m = DocModel(paragraphs=base.paragraphs, layout=layout,
                     header=base.header, footer=base.footer)
        hs = _hashes(m, tmp_path, name)
        removed, added = _multiset_symdiff(base_ms, hs)
        variants.append({
            "name": name,
            "n_base_chunks": len(base_hashes),
            "n_variant_chunks": len(hs),
            "n_removed": sum(removed.values()),
            "n_added": sum(added.values()),
            "intersection_size": sum((Counter(base_hashes) & Counter(hs)).values()),
        })

    # Smaller body font (more text fits per page → fewer pages).
    _try("smaller_font", replace(base.layout, body_size=9.0, head_size=12.0))
    # Larger margins (less text per page → more pages).
    _try("larger_margins", replace(base.layout, margin_x=120.0))
    # Letter-size page (different height).
    _try("us_letter", replace(base.layout, page_w=612.0, page_h=792.0,
                              footer_y=762.0))
    # Wider page (different width).
    _try("wider_page", replace(base.layout, page_w=700.0))

    (artifacts_dir / "d_repagination.json").write_text(
        json.dumps({"base_n_chunks": len(base_hashes), "variants": variants},
                   indent=2, sort_keys=True)
    )

    # Don't assert equality — the report quantifies the divergence.  Just
    # assert no variant collapsed to zero (which would indicate the
    # repagination triggered some other failure mode like single-page
    # furniture collapse).
    for v in variants:
        assert v["n_variant_chunks"] > 0, f"variant {v['name']} produced 0 chunks"


# ---------------------------------------------------------------------------
# Section reorder: swap two top-level sections; multiset must be identical.
# ---------------------------------------------------------------------------


def test_section_reorder_stability(tmp_path: Path, artifacts_dir: Path) -> None:
    base = base_document(num_sections=6, paras_per_section=3)
    base_hashes = _hashes(base, tmp_path, "ro_base")
    heading_indices = [i for i, p in enumerate(base.paragraphs) if p.is_heading]
    # Swap second and fifth top-level sections (well inside the doc).
    variant = reorder_sections(base, heading_indices[1], heading_indices[4])
    v_hashes = _hashes(variant, tmp_path, "ro_variant")
    removed, added = _multiset_symdiff(base_hashes, v_hashes)
    artifact = {
        "n_base_chunks": len(base_hashes),
        "n_variant_chunks": len(v_hashes),
        "n_removed": sum(removed.values()),
        "n_added": sum(added.values()),
        "removed_hashes": list(removed.elements()),
        "added_hashes": list(added.elements()),
    }
    (artifacts_dir / "d_section_reorder.json").write_text(
        json.dumps(artifact, indent=2, sort_keys=True)
    )
    assert sum(removed.values()) == sum(added.values()) == 0, (
        f"section reorder perturbed {sum(removed.values())} chunks; "
        "expected zero — position is supposed to be out of scope.  "
        f"removed={sum(removed.values())} added={sum(added.values())}"
    )


# ---------------------------------------------------------------------------
# Header/footer text variation: body chunks must be unaffected.
# ---------------------------------------------------------------------------


def test_header_variation_stability(tmp_path: Path, artifacts_dir: Path) -> None:
    """Different running header text on every page; body chunks unchanged."""
    base = base_document()
    base_hashes = _hashes(base, tmp_path, "hd_base")

    # Per-page header content variation.  Each page gets a different header.
    overrides = {i + 1: f"Different Header {i + 1}" for i in range(20)}
    variant = vary_headers(base, overrides)
    v_hashes = _hashes(variant, tmp_path, "hd_variant")

    removed, added = _multiset_symdiff(base_hashes, v_hashes)
    artifact = {
        "n_base_chunks": len(base_hashes),
        "n_variant_chunks": len(v_hashes),
        "n_removed": sum(removed.values()),
        "n_added": sum(added.values()),
        "removed_hashes": list(removed.elements()),
        "added_hashes": list(added.elements()),
    }
    (artifacts_dir / "d_header_variation.json").write_text(
        json.dumps(artifact, indent=2, sort_keys=True)
    )
    assert sum(removed.values()) == 0 and sum(added.values()) == 0, (
        f"header text variation perturbed body chunks: "
        f"removed={sum(removed.values())}, added={sum(added.values())}"
    )
