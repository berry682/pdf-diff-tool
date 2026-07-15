"""Render a Stage-3 diff.json to a standalone HTML report.

The offline front door to Stage 4: no server, no models — just a final
``AdjudicationResult`` on disk plus the two Stage-1 chunk stores it references (for
the text of hash-``unchanged`` pairs and every record's section path).

    python -m stage4_review.report out/orig__rev.diff.json --store out -o report.html

The ``--store`` directory defaults to the folder the diff.json lives in; the
output path defaults to ``{orig}__{rev}.report.html`` beside it.
"""

from __future__ import annotations

from pathlib import Path

from stage1_ingestion.store import load_document
from stage3_adjudication.route import read_result
from stage3_adjudication.types import AdjudicationResult
from stage4_review.render import render_html
from stage4_review.view import DiffView, build_view


def build_report(
    diff_path: str | Path,
    store_dir: str | Path | None = None,
) -> tuple[DiffView, str]:
    """Load a diff.json (+ its stores) and return ``(view, html)``."""
    diff_path = Path(diff_path)
    store_dir = Path(store_dir) if store_dir is not None else diff_path.parent

    result: AdjudicationResult = read_result(diff_path)
    original_chunks, _ = load_document(store_dir, result.original_doc_id)
    revision_chunks, _ = load_document(store_dir, result.revision_doc_id)

    view = build_view(result, original_chunks, revision_chunks)
    return view, render_html(view)


def _default_out(result_orig: str, result_rev: str, diff_path: Path) -> Path:
    return diff_path.parent / f"{result_orig}__{result_rev}.report.html"


def main() -> None:
    """CLI entry point (``python -m stage4_review.report`` / ``pdf-diff-report``)."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m stage4_review.report",
        description="Render a Stage-3 diff.json to a standalone HTML report.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("diff_json", metavar="DIFF_JSON",
                        help="Path to the Stage-3 AdjudicationResult JSON.")
    parser.add_argument("--store", metavar="DIR", default=None,
                        help="Directory the Stage-1 chunk stores live in "
                             "(default: the folder the diff.json is in).")
    parser.add_argument("-o", "--out", metavar="PATH", default=None,
                        help="Output HTML path (default: {orig}__{rev}.report.html).")
    args = parser.parse_args()

    diff_path = Path(args.diff_json)
    view, html_doc = build_report(diff_path, args.store)
    out_path = (
        Path(args.out)
        if args.out
        else _default_out(view.original_doc_id, view.revision_doc_id, diff_path)
    )
    out_path.write_text(html_doc, encoding="utf-8")
    print(f"Wrote {out_path} ({len(html_doc):,} bytes)")


if __name__ == "__main__":
    main()
