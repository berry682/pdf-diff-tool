"""Category E — Performance / memory at scale.

Generate a large synthetic document and measure ingestion time + peak RSS.
The test asserts only an upper-bound sanity ceiling; the actual numbers are
recorded in the report.

Memory measurement uses ``resource.getrusage`` (POSIX-only).  On macOS the
``ru_maxrss`` value is in BYTES; on Linux it is in KILOBYTES.  We normalize
to MiB and detect the platform.
"""

from __future__ import annotations

import gc
import json
import resource
import sys
import time
from pathlib import Path

import pytest

from stage1_ingestion.pipeline import ingest
from tests.stress.synth import DocModel, Paragraph, Layout, _LOREM, render


# Generation target.  Each "section" turns into ~1 chunk; we want a few
# thousand chunks (and pages) so peak memory is visible.  Default keeps CI
# wall-clock under ~60s.
DEFAULT_SECTIONS = int(__import__("os").environ.get("STRESS_E_SECTIONS", "2000"))


def _maxrss_mib() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024 * 1024)  # macOS reports bytes
    return rss / 1024              # Linux reports KiB


def _word(n: int) -> str:
    """Return a unique non-numeric word per integer index.

    Avoids the digit-masking furniture collision that would otherwise mask
    every "Section <n>" into the same key and wipe the whole document.
    """
    alpha = "abcdefghijklmnopqrstuvwxyz"
    out = ""
    n += 1
    while n > 0:
        n, r = divmod(n - 1, 26)
        out = alpha[r] + out
    return out


def _make_huge_doc(num_sections: int) -> DocModel:
    """A tall doc with one heading + one body paragraph per section."""
    paras: list[Paragraph] = []
    for s in range(num_sections):
        tag = _word(s)
        paras.append(Paragraph(text=f"Heading {tag}", is_heading=True))
        paras.append(Paragraph(text=f"Section {tag}. {_LOREM} {_LOREM}"))
    return DocModel(paragraphs=paras)


@pytest.mark.slow
def test_large_document_performance(tmp_path: Path, artifacts_dir: Path) -> None:
    gc.collect()
    rss_before = _maxrss_mib()

    model = _make_huge_doc(DEFAULT_SECTIONS)
    pdf_path = tmp_path / "huge.pdf"

    t0 = time.perf_counter()
    render(model, pdf_path)
    t_render = time.perf_counter() - t0
    pdf_bytes = pdf_path.stat().st_size

    t1 = time.perf_counter()
    m = ingest(pdf_path, "huge", tmp_path / "huge_out")
    t_ingest = time.perf_counter() - t1

    rss_after = _maxrss_mib()
    rss_delta = rss_after - rss_before

    result = {
        "num_sections": DEFAULT_SECTIONS,
        "pdf_size_mib": round(pdf_bytes / (1024 * 1024), 2),
        "chunk_count": m.chunk_count,
        "t_render_sec": round(t_render, 3),
        "t_ingest_sec": round(t_ingest, 3),
        "rss_before_mib": round(rss_before, 1),
        "rss_after_mib": round(rss_after, 1),
        "rss_delta_mib": round(rss_delta, 1),
        "platform": sys.platform,
    }
    (artifacts_dir / "e_performance.json").write_text(
        json.dumps(result, indent=2, sort_keys=True)
    )
    # Generous ceiling: 4 GiB peak RSS, 10 minutes ingest.  The point of the
    # test is the recorded number, not the threshold.
    assert rss_after < 4096, f"peak RSS too high: {rss_after:.1f} MiB"
    assert t_ingest < 600, f"ingest too slow: {t_ingest:.1f}s"
