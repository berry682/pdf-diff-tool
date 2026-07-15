"""Synthetic PDF generator for stress-testing the ingestion pipeline.

Builds deterministic, controlled PDFs from a small declarative model and
provides helpers for variant generation (single-word edit, repagination,
section reorder, header text variation).  All coordinates and font choices
are fixed; identical model inputs always produce identical PDF bytes (PyMuPDF
``no_new_id=True``).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import pymupdf


# ---------------------------------------------------------------------------
# Page-layout constants.  The defaults reproduce the A4 layout from
# tests/conftest.py so that synthetic PDFs feel comparable to the unit-test
# fixture; variant builders override individual fields to change page geometry.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Layout:
    """Geometric description of a single page family.

    All values are in PDF points (1/72 inch).  Coordinates use PyMuPDF
    screen convention (origin top-left, y grows downward) — same as the
    extractor consumes.
    """

    page_w: float = 595.0          # A4 width
    page_h: float = 842.0          # A4 height
    margin_x: float = 72.0
    header_y: float = 20.0
    footer_y: float = 812.0        # page_h - 30
    body_top: float = 60.0
    body_size: float = 11.0
    head_size: float = 14.0
    line_leading: float = 4.0      # extra leading added on top of fontsize
    paragraph_gap: float = 10.0    # extra gap between paragraphs
    body_font: str = "helv"
    bold_font: str = "hebo"
    bold_head: bool = True


@dataclass
class Paragraph:
    """One paragraph or heading in the synthetic model.

    *text* is a single logical string.  The renderer wraps it onto lines no
    wider than the page text-width.  When *is_heading* is True the paragraph
    is rendered at *Layout.head_size* in bold.
    """

    text: str
    is_heading: bool = False


@dataclass
class DocModel:
    """The full content model for one synthetic document.

    Pages are not modelled explicitly: the renderer flows paragraphs and
    inserts page breaks as needed.  *header* / *footer* are formatted with
    ``{page}`` placeholders (1-based page number).
    """

    paragraphs: list[Paragraph] = field(default_factory=list)
    header: str = "ACME Confidential"
    footer: str = "Page {page}"
    layout: Layout = field(default_factory=Layout)
    # Per-page header overrides (1-based page index).  Used to stress
    # header-content variation: when a page index appears here, its value
    # replaces *header* for that page.
    header_per_page: dict[int, str] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Text-wrapping helper.
# ---------------------------------------------------------------------------


def _wrap(text: str, width_pts: float, fontname: str, fontsize: float) -> list[str]:
    """Greedy word-wrap *text* into lines no wider than *width_pts*.

    Uses :meth:`pymupdf.Font.text_length` for width measurement so the wrap
    matches what PyMuPDF actually renders.  Falls back to a coarse estimate
    if the font cannot be loaded.
    """
    try:
        font = pymupdf.Font(fontname=fontname)
        measure = lambda s: font.text_length(s, fontsize=fontsize)
    except Exception:
        # Rough fallback: avg glyph width = 0.5 * fontsize.
        measure = lambda s: 0.5 * fontsize * len(s)

    words = text.split(" ")
    if not words:
        return [""]
    lines: list[str] = []
    cur = words[0]
    for w in words[1:]:
        trial = cur + " " + w
        if measure(trial) <= width_pts:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


# ---------------------------------------------------------------------------
# Renderer.
# ---------------------------------------------------------------------------


def render(model: DocModel, out_path: str | Path) -> Path:
    """Render *model* to *out_path* and return the path.

    The renderer flows paragraphs top-to-bottom, opening a new page when the
    next paragraph would not fit within the body area.  Header and footer are
    drawn on every page after the body is laid out.
    """
    out_path = Path(out_path)
    layout = model.layout
    body_top = layout.body_top
    body_bottom = layout.page_h - 40.0  # leave room for footer
    text_width = layout.page_w - 2 * layout.margin_x

    doc = pymupdf.open()

    page = doc.new_page(width=layout.page_w, height=layout.page_h)
    page_count = 1
    y = body_top

    # Each visual line is emitted with its own insert_text call so PyMuPDF
    # records it as a separate block.  That matches the layout the chunker's
    # gap heuristic was designed for (intra-paragraph gap = line_leading,
    # inter-paragraph gap = paragraph_gap, with paragraph_gap > 1.5 *
    # line_leading required for the chunker to split between paragraphs).
    for para in model.paragraphs:
        fontsize = layout.head_size if para.is_heading else layout.body_size
        fontname = layout.bold_font if (para.is_heading and layout.bold_head) else layout.body_font
        lines = _wrap(para.text, text_width, fontname, fontsize)
        line_h = fontsize + layout.line_leading
        block_h = line_h * len(lines)

        if y + block_h > body_bottom:
            page = doc.new_page(width=layout.page_w, height=layout.page_h)
            page_count += 1
            y = body_top

        for line in lines:
            page.insert_text((layout.margin_x, y), line,
                             fontsize=fontsize, fontname=fontname)
            y += line_h

        y += layout.paragraph_gap

    # Stamp header/footer on every page (re-fetch via index — prior page
    # references can become invalid after subsequent doc.new_page calls).
    for idx in range(page_count):
        page_num = idx + 1
        p = doc[idx]
        header_text = model.header_per_page.get(page_num, model.header)
        if header_text:
            p.insert_text((layout.margin_x, layout.header_y), header_text.format(page=page_num),
                          fontsize=layout.body_size, fontname=layout.body_font)
        if model.footer:
            p.insert_text((layout.margin_x, layout.footer_y), model.footer.format(page=page_num),
                          fontsize=layout.body_size, fontname=layout.body_font)

    doc.save(str(out_path), no_new_id=True)
    doc.close()
    return out_path


# ---------------------------------------------------------------------------
# Variant builders.
# ---------------------------------------------------------------------------


def edit_word(model: DocModel, para_index: int, word_index: int, new_word: str) -> DocModel:
    """Return a copy of *model* where one word in one paragraph is replaced.

    Indices are 0-based.  Raises IndexError if either index is out of range.
    """
    new_paragraphs = [replace(p) for p in model.paragraphs]
    p = new_paragraphs[para_index]
    words = p.text.split(" ")
    words[word_index] = new_word
    new_paragraphs[para_index] = replace(p, text=" ".join(words))
    return replace(model, paragraphs=new_paragraphs)


def reorder_sections(model: DocModel, section_a: int, section_b: int) -> DocModel:
    """Swap two top-level sections (identified by their heading paragraph index).

    A section runs from its heading paragraph (inclusive) up to but not
    including the next heading at the same or shallower level.  This helper
    treats every ``is_heading=True`` paragraph as a section boundary —
    sufficient for stress tests that build only one heading level.
    """
    heading_indices = [i for i, p in enumerate(model.paragraphs) if p.is_heading]
    if section_a not in heading_indices or section_b not in heading_indices:
        raise ValueError("section_a and section_b must be heading paragraph indices")

    def _section_slice(start: int) -> slice:
        pos = heading_indices.index(start)
        end = heading_indices[pos + 1] if pos + 1 < len(heading_indices) else len(model.paragraphs)
        return slice(start, end)

    sa = _section_slice(section_a)
    sb = _section_slice(section_b)
    # Require non-overlapping and order-independent input.
    if sa.start <= sb.start:
        first, second = sa, sb
    else:
        first, second = sb, sa
    if first.stop > second.start:
        raise ValueError("section slices overlap")

    paras = model.paragraphs
    new_paragraphs = (
        paras[: first.start]
        + paras[second.start : second.stop]
        + paras[first.stop : second.start]
        + paras[first.start : first.stop]
        + paras[second.stop :]
    )
    return replace(model, paragraphs=new_paragraphs)


def vary_headers(model: DocModel, per_page: dict[int, str]) -> DocModel:
    """Return a copy with *per_page* overrides for the running header text."""
    merged = {**model.header_per_page, **per_page}
    return replace(model, header_per_page=merged)


# ---------------------------------------------------------------------------
# Convenience: build a multi-section "lorem ipsum"-style base document.
# ---------------------------------------------------------------------------


_LOREM = (
    "Lorem ipsum dolor sit amet consectetur adipiscing elit sed do "
    "eiusmod tempor incididunt ut labore et dolore magna aliqua. Ut enim "
    "ad minim veniam quis nostrud exercitation ullamco laboris nisi ut "
    "aliquip ex ea commodo consequat. Duis aute irure dolor in "
    "reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla "
    "pariatur. Excepteur sint occaecat cupidatat non proident sunt in "
    "culpa qui officia deserunt mollit anim id est laborum."
)

# A handful of distinct seeds so paragraphs differ from each other.
_SEEDS = [
    "Alpha section discusses configuration semantics.",
    "Beta section explores boundary conditions thoroughly.",
    "Gamma section enumerates failure modes and recovery.",
    "Delta section catalogues empirical results in tabular form.",
    "Epsilon section gathers references and recommendations.",
    "Zeta section concludes with limitations and future work.",
    "Eta section addresses operational constraints.",
    "Theta section reviews the cryptographic primitives.",
]


def base_document(
    num_sections: int = 6,
    paras_per_section: int = 3,
    layout: Layout | None = None,
) -> DocModel:
    """Return a deterministic multi-section model suitable for variant tests.

    The defaults produce enough body content to span at least three pages
    with the default Layout — required because the furniture heuristic with
    ``min_page_fraction=0.5`` reduces to "remove every block" on documents
    of one or two pages (see STRESS_REPORT.md).
    """
    # NOTE on heading text: numeric prefixes like "1. Section" all mask to
    # "#. Section #" in furniture.py and can collide with other numbered
    # headings at similar y positions across pages — see STRESS_REPORT.md.
    # Variant tests need stable section names, so we use distinct words.
    NAMES = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta",
             "Eta", "Theta", "Iota", "Kappa", "Lambda", "Mu"]
    paragraphs: list[Paragraph] = []
    for s in range(num_sections):
        name = NAMES[s % len(NAMES)]
        paragraphs.append(Paragraph(text=f"Chapter {name}",
                                    is_heading=True))
        seed = _SEEDS[s % len(_SEEDS)]
        for p in range(paras_per_section):
            paragraphs.append(Paragraph(
                text=f"{seed} Paragraph {p + 1}. {_LOREM}",
            ))
    return DocModel(paragraphs=paragraphs, layout=layout or Layout())


# ---------------------------------------------------------------------------
# Adversarial synth: dehyphenation edge cases, NFKC mutations,
# headings of mixed shape, list items.
# ---------------------------------------------------------------------------


def adversarial_document() -> DocModel:
    """A multi-page model that loads category-B probes with edge cases.

    Includes:
      * compound terms that are legitimately hyphenated and might be split at
        the line end ("well-known", "state-of-the-art", "e-mail", "2020-2021")
      * a superscript footnote marker (U+00B2 ²) embedded mid-word
      * a vulgar fraction (U+00BD ½) that NFKC folds to "1⁄2"
      * a numbered heading and a short bold heading
    """
    L = _LOREM
    LL = L + " " + L
    paras = [
        Paragraph(text="Introduction", is_heading=True),
        Paragraph(text=(
            "This document is well-known to be a state-of-the-art reference. "
            "Please send feedback by e-mail or visit our 2020-2021 archive. "
            + LL
        )),
        Paragraph(text=(
            "Footnote markers like this² appear in the body. "
            "Half a unit is ½ of the whole. " + LL
        )),
        Paragraph(text="Methods", is_heading=True),
        Paragraph(text=(
            "The method follows a two-step process. " + LL
        )),
        Paragraph(text=(
            "Care was taken with multi-line hyphenated compounds: well-known "
            "concepts and e-mail addresses must survive normalization. " + LL
        )),
        Paragraph(text="Discussion", is_heading=True),
        Paragraph(text=LL),
        Paragraph(text=LL),
        Paragraph(text=L),
        Paragraph(text="Conclusion", is_heading=True),
        Paragraph(text=LL),
        Paragraph(text=L),
    ]
    return DocModel(paragraphs=paras)
