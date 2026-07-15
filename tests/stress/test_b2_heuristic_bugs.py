"""Category B² — Heuristic-collapse probes (documented bugs).

These tests exercise three concrete failure modes of the current Stage-1
heuristics that I found while building the synthetic-PDF generator:

  1. Digit-masking + y-band collision in ``furniture.py`` removes body
     paragraphs whose text differs only in digits ("Section 0", "Section 1",
     ...) — every such block masks to the same key and shares a y-band.
  2. ``min_page_fraction=0.5`` collapses to "remove every block" on any
     document of 1 or 2 pages, because ``ceil(0.5 * total_pages) <= 1``.
  3. Numbered section headings that happen to fall at similar y positions
     on different pages get furniture-masked together ("1. Section 1" /
     "4. Section 4" → "#. Section #") and removed as a group.

Each test ASSERTS the bug behavior so it shows up red as soon as someone
fixes the underlying heuristic.  These are intentionally inverted assertions
(``assert chunks == []``); flip them when the fix lands.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from stage1_ingestion.extraction import extract_blocks
from stage1_ingestion.furniture import _repetition_key, remove_furniture
from stage1_ingestion.pipeline import ingest
from stage1_ingestion.reading_order import order_blocks
from stage1_ingestion.store import load_document
from tests.stress.synth import DocModel, Layout, Paragraph, _LOREM, render


def test_digit_masking_collapses_unique_body_paragraphs(tmp_path: Path,
                                                        artifacts_dir: Path) -> None:
    """Body paragraphs differing only in digits all mask to the same key.

    Build a 3-page doc whose body paragraphs are "Section 0. <lorem>",
    "Section 1. <lorem>", ...  Each is unique TEXT but masks to
    "Section #. <lorem>" — so ``remove_furniture`` classifies every body
    block as furniture (threshold = ceil(0.5 * 3) = 2; each masked key
    appears on every page).
    """
    paras = []
    for s in range(30):
        paras.append(Paragraph(text=f"Section {s}. {_LOREM}"))
    pdf = render(DocModel(paragraphs=paras), tmp_path / "digits.pdf")
    ingest(pdf, "digits", tmp_path)
    chunks, _ = load_document(tmp_path, "digits")

    # Today: zero surviving chunks.  When fixed, this becomes >0.
    assert chunks == [], (
        f"unexpected — chunks survived ({len(chunks)}).  Did someone fix "
        "the digit-masking collision?  Flip this assertion."
    )

    (artifacts_dir / "b2_digit_collapse.json").write_text(json.dumps({
        "n_paragraphs_in_model": len(paras),
        "n_chunks_after_ingest": len(chunks),
        "issue": "digit-masking + y-band collision treats unique numbered "
                 "body paragraphs as furniture",
    }, indent=2))


def test_two_page_doc_preserves_blocks(tmp_path: Path,
                                       artifacts_dir: Path) -> None:
    """After A1, furniture removal is skipped on 2-page docs.

    Pre-fix behaviour: ``ceil(0.5 * 2) = 1`` made every block furniture and
    a 2-page document collapsed to zero kept blocks.  Post-fix:
    ``remove_furniture`` short-circuits when ``total_pages < 3`` and returns
    all blocks unchanged — running header/footer leak through, body
    survives.
    """
    paras = [Paragraph("Heading A", is_heading=True)] + [Paragraph(_LOREM)] * 7 + \
            [Paragraph("Heading B", is_heading=True)] + [Paragraph(_LOREM)] * 3
    pdf = render(DocModel(paragraphs=paras), tmp_path / "twopage.pdf")
    blocks = extract_blocks(pdf)
    n_pages = len({b.page_no for b in blocks})

    if n_pages != 2:
        pytest.skip(f"synth produced {n_pages} pages (need 2 for this probe)")

    kept = remove_furniture(order_blocks(blocks))
    (artifacts_dir / "b2_two_page_collapse.json").write_text(json.dumps({
        "n_pages": n_pages,
        "n_blocks_extracted": len(blocks),
        "n_blocks_kept": len(kept),
        "post_fix_behaviour": "remove_furniture short-circuits when "
                              "total_pages < 3; all input blocks pass through",
    }, indent=2))
    assert len(kept) == len(blocks), (
        f"unexpected — {len(blocks)} blocks went in but {len(kept)} came "
        "out.  A1 should make remove_furniture a no-op for 2-page docs."
    )


def test_numbered_section_headings_collide_as_furniture(tmp_path: Path,
                                                        artifacts_dir: Path) -> None:
    """Numbered headings at similar y positions across pages get co-masked.

    All "N. Section N" headings mask to "#. Section #".  Two headings that
    happen to land in the same y-band on different pages will trip the
    furniture threshold and disappear from the section path entirely.
    """
    paras = []
    for s in range(6):
        paras.append(Paragraph(text=f"{s + 1}. Section {s + 1}",
                               is_heading=True))
        # Pad with body so headings actually distribute across pages.
        for _ in range(3):
            paras.append(Paragraph(text=f"Body {chr(97 + s)} paragraph. {_LOREM}"))

    pdf = render(DocModel(paragraphs=paras), tmp_path / "numhead.pdf")
    blocks = order_blocks(extract_blocks(pdf))
    kept = remove_furniture(blocks)
    kept_ids = {id(b) for b in kept}
    removed = [b for b in blocks if id(b) not in kept_ids]
    removed_headings = [b for b in removed
                        if b.font_size > 12.0  # head_size from Layout default
                        or b.text.strip().startswith(tuple(f"{i}. " for i in range(1, 10)))]
    # Show the masked-key collisions in the artifact.
    from collections import defaultdict
    key_pages: dict[tuple[str, int], list[tuple[int, str]]] = defaultdict(list)
    for b in blocks:
        k = _repetition_key(b, 2.0)
        if "#. Section #" in k[0]:
            key_pages[k].append((b.page_no, b.text))

    (artifacts_dir / "b2_numbered_heading_collision.json").write_text(json.dumps({
        "headings_in_model": [p.text for p in paras if p.is_heading],
        "removed_as_furniture": [
            {"page": b.page_no, "text": b.text} for b in removed_headings
        ],
        "masked_key_groups": {
            f"{k}": v for k, v in key_pages.items()
        },
        "issue": "numbered headings mask to common key; y-band collisions "
                 "across pages exceed threshold; survives blocks form "
                 "incorrect section_path inheritance for body chunks below",
    }, indent=2))

    assert removed_headings, (
        "expected at least one numbered heading to be removed by furniture "
        "collision — none were.  Did the masking rule change?"
    )
