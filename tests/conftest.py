"""Pytest configuration and shared fixtures for the ingestion test suite."""

from pathlib import Path

import pymupdf
import pytest


# ---------------------------------------------------------------------------
# Fixed layout constants — every coordinate is hardcoded so the PDF bytes are
# reproducible across runs (no randomness, no timestamps in content).
# ---------------------------------------------------------------------------

PAGE_W = 595.0   # A4 width  (points)
PAGE_H = 842.0   # A4 height (points)

MARGIN_X = 72.0  # left / right margin
HEADER_Y = 20.0  # top of header text (measured from page top in PyMuPDF coords)
FOOTER_Y = PAGE_H - 30.0  # top of footer text

BODY_TOP = 60.0   # first body line starts here
LINE_H = 16.0     # normal line height
HEAD_H = 22.0     # heading line height (larger font)
GAP_H = 10.0      # blank-line gap between paragraphs

BODY_FONT = "helv"   # Helvetica — always available in PyMuPDF
BODY_SIZE = 11.0
HEAD_SIZE = 14.0     # > BODY_SIZE * 1.15  →  detected as heading

# Ordered list of TrueType/OpenType font paths that include the fi-ligature
# glyph (U+FB01).  The built-in Type1 "helv" lacks that glyph and silently
# substitutes a placeholder, so a real font must be found at fixture-build
# time.  Paths cover macOS, RHEL/CentOS 8, and Debian/Ubuntu.
_UNICODE_FONT_CANDIDATES: list[str] = [
    "/System/Library/Fonts/Helvetica.ttc",                          # macOS
    "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",       # RHEL 8 (liberation-fonts)
    "/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf",  # RHEL 8 alternate layout
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",                       # RHEL 8 (dejavu-fonts)
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",              # Debian/Ubuntu
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",  # Ubuntu
]
_UNICODE_FONTNAME = "uni-ttf"   # local PDF name used when registering with a page


def _find_unicode_font() -> str | None:
    """Return the first candidate font path that has the fi-ligature glyph.

    Returns None if no suitable font is found; callers must handle that case
    (typically by skipping ligature-dependent tests).
    """
    for path in _UNICODE_FONT_CANDIDATES:
        try:
            if pymupdf.Font(fontfile=path).has_glyph(0xFB01):
                return path
        except Exception:
            continue
    return None


# Resolved once at import time so all tests and the fixture share the same
# value without repeated filesystem probing.
UNICODE_FONT_PATH: str | None = _find_unicode_font()


def _insert_text(page: pymupdf.Page, x: float, y: float, text: str,
                 fontsize: float = BODY_SIZE, bold: bool = False,
                 use_unicode_font: bool = False) -> None:
    """Insert a single line of text at (x, y) in screen coordinates.

    When *use_unicode_font* is True the resolved TrueType font is registered
    on the page (idempotent — PyMuPDF returns the same xref on repeat calls)
    and used instead of the built-in Type1 font, enabling full Unicode
    coverage.  Raises RuntimeError if no Unicode font was found on this system.
    """
    if use_unicode_font:
        if UNICODE_FONT_PATH is None:
            raise RuntimeError(
                "No TrueType font with U+FB01 found; "
                f"searched: {_UNICODE_FONT_CANDIDATES}"
            )
        page.insert_font(fontname=_UNICODE_FONTNAME, fontfile=UNICODE_FONT_PATH)
        fontname = _UNICODE_FONTNAME
    else:
        fontname = "hebo" if bold else BODY_FONT
    page.insert_text((x, y), text, fontsize=fontsize, fontname=fontname)


# body_lines items: (text, fontsize, is_bold, use_unicode_font).
# The 4th element defaults to False when omitted via _line() below.
_BodyLine = tuple[str, float, bool, bool]


def _line(text: str, size: float = BODY_SIZE, bold: bool = False,
          unicode_font: bool = False) -> _BodyLine:
    """Convenience constructor for a body-line tuple."""
    return (text, size, bold, unicode_font)


def _build_page(doc: pymupdf.Document, page_num: int,  # 1-based for display
                body_lines: list[_BodyLine]) -> None:
    """Add one page with header, footer, and the provided body lines.

    body_lines items: (text, fontsize, is_bold, use_unicode_font).
    A line whose text is "" inserts a blank-line gap instead of text.
    """
    page = doc.new_page(width=PAGE_W, height=PAGE_H)

    # Header and footer (furniture — present on every page)
    _insert_text(page, MARGIN_X, HEADER_Y, "ACME Confidential",
                 fontsize=BODY_SIZE, bold=False)
    _insert_text(page, MARGIN_X, FOOTER_Y, f"Page {page_num}",
                 fontsize=BODY_SIZE, bold=False)

    y = BODY_TOP
    for text, fsize, bold, unicode_font in body_lines:
        if text == "":
            # blank line / paragraph gap
            y += GAP_H
        else:
            _insert_text(page, MARGIN_X, y, text, fontsize=fsize, bold=bold,
                         use_unicode_font=unicode_font)
            y += fsize + 4  # advance by font size plus small leading


@pytest.fixture(scope="session")
def sample_pdf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build a deterministic 3-page PDF and return its Path.

    The PDF exercises every feature that downstream stages must handle:
    - Running header and footer (furniture) on every page.
    - Section headings in a larger bold font.
    - Body paragraphs separated by blank-line gaps.
    - A soft-hyphen line-break ("inter-" / "national") rendered as two
      consecutive lines to simulate a hyphenated word split across lines.
    - A fi-ligature character (U+FB01 ﬁ) embedded via a TrueType font located
      by _find_unicode_font().  The built-in Type1 "helv" lacks that glyph.
      If no suitable font is available the ligature lines are omitted and
      ligature-dependent tests skip themselves via UNICODE_FONT_PATH checks.
    - Curly double quotes (" / ") in body text.
    All coordinates and text content are fixed constants, guaranteeing that
    every invocation produces an identical byte sequence from PyMuPDF.
    """
    out_dir: Path = tmp_path_factory.mktemp("pdfs")
    pdf_path: Path = out_dir / "sample.pdf"

    doc = pymupdf.open()  # new empty document

    # Lines that need U+FB01 are included only when a suitable font exists;
    # otherwise they are replaced with plain-ASCII equivalents so the rest of
    # the fixture remains usable on systems without such a font.
    if UNICODE_FONT_PATH is not None:
        ligature_lines: list[_BodyLine] = [
            _line("ﬁle formats must follow the “standard” schema.",
                  unicode_font=True),
            _line("All ﬁelds are required unless marked optional.",
                  unicode_font=True),
        ]
    else:
        ligature_lines = [
            _line('fi-ligature unavailable on this system (no suitable font).'),
        ]

    # ------------------------------------------------------------------
    # Page 1
    # ------------------------------------------------------------------
    _build_page(doc, page_num=1, body_lines=[
        _line("1. Introduction", HEAD_SIZE, bold=True),
        _line(""),  # paragraph gap
        _line("This document describes the ACME system."),
        _line("It covers setup, usage, and known limitations."),
        _line(""),
        *ligature_lines,
        _line(""),
        # Hyphenated word split across two lines ("inter-" / "national").
        _line("The protocol is used for inter-"),
        _line("national data exchange across regions."),
    ])

    # ------------------------------------------------------------------
    # Page 2
    # ------------------------------------------------------------------
    _build_page(doc, page_num=2, body_lines=[
        _line("2. Methods", HEAD_SIZE, bold=True),
        _line(""),
        _line("We evaluated three approaches to data collection."),
        _line("Each approach was assessed on accuracy and speed."),
        _line(""),
        _line("2.1 Setup", HEAD_SIZE, bold=True),
        _line(""),
        _line("The lab environment was configured with the following tools."),
        _line("All servers ran the same firmware version."),
        _line(""),
        _line("Instruments were calibrated before each session."),
        _line("Calibration logs are stored in Appendix A."),
    ])

    # ------------------------------------------------------------------
    # Page 3
    # ------------------------------------------------------------------
    _build_page(doc, page_num=3, body_lines=[
        _line("Conclusions", HEAD_SIZE, bold=True),
        _line(""),
        _line("The results confirm the hypothesis stated in Section 1."),
        _line("Further work is needed to validate edge cases."),
        _line(""),
        _line("All source code is available upon request."),
        _line("Contact the corresponding author for access details."),
    ])

    # no_new_id=True suppresses the random document-ID PyMuPDF would otherwise
    # embed in the trailer, which is the only source of non-determinism here.
    doc.save(str(pdf_path), no_new_id=True)
    doc.close()
    return pdf_path
