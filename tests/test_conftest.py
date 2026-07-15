"""Smoke tests for the sample_pdf fixture."""

from pathlib import Path

import pymupdf


def test_sample_pdf_exists(sample_pdf: Path) -> None:
    assert sample_pdf.exists(), "fixture PDF was not created on disk"


def test_sample_pdf_has_three_pages(sample_pdf: Path) -> None:
    doc = pymupdf.open(str(sample_pdf))
    try:
        assert doc.page_count == 3, f"expected 3 pages, got {doc.page_count}"
    finally:
        doc.close()


def test_sample_pdf_is_deterministic(tmp_path_factory, sample_pdf: Path) -> None:
    """Building the PDF twice (different tmp dirs) must yield identical bytes.

    The second build replicates the fixture's logic exactly, including the
    UNICODE_FONT_PATH branch, so both builds use the same set of lines.
    """
    import tests.conftest as cf

    second_path: Path = tmp_path_factory.mktemp("pdfs2") / "sample2.pdf"

    # Mirror the fixture's ligature_lines branch so both builds are identical.
    if cf.UNICODE_FONT_PATH is not None:
        ligature_lines = [
            cf._line('ﬁle formats must follow the “standard” schema.',
                     unicode_font=True),
            cf._line("All ﬁelds are required unless marked optional.",
                     unicode_font=True),
        ]
    else:
        ligature_lines = [
            cf._line("fi-ligature unavailable on this system (no suitable font)."),
        ]

    doc = pymupdf.open()

    cf._build_page(doc, 1, [
        cf._line("1. Introduction", cf.HEAD_SIZE, bold=True),
        cf._line(""),
        cf._line("This document describes the ACME system."),
        cf._line("It covers setup, usage, and known limitations."),
        cf._line(""),
        *ligature_lines,
        cf._line(""),
        cf._line("The protocol is used for inter-"),
        cf._line("national data exchange across regions."),
    ])
    cf._build_page(doc, 2, [
        cf._line("2. Methods", cf.HEAD_SIZE, bold=True),
        cf._line(""),
        cf._line("We evaluated three approaches to data collection."),
        cf._line("Each approach was assessed on accuracy and speed."),
        cf._line(""),
        cf._line("2.1 Setup", cf.HEAD_SIZE, bold=True),
        cf._line(""),
        cf._line("The lab environment was configured with the following tools."),
        cf._line("All servers ran the same firmware version."),
        cf._line(""),
        cf._line("Instruments were calibrated before each session."),
        cf._line("Calibration logs are stored in Appendix A."),
    ])
    cf._build_page(doc, 3, [
        cf._line("Conclusions", cf.HEAD_SIZE, bold=True),
        cf._line(""),
        cf._line("The results confirm the hypothesis stated in Section 1."),
        cf._line("Further work is needed to validate edge cases."),
        cf._line(""),
        cf._line("All source code is available upon request."),
        cf._line("Contact the corresponding author for access details."),
    ])
    doc.save(str(second_path), no_new_id=True)
    doc.close()

    assert sample_pdf.read_bytes() == second_path.read_bytes(), (
        "Two identical builds produced different bytes — non-deterministic PDF output"
    )
