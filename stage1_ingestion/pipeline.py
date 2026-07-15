"""End-to-end ingestion pipeline.

Wires the eight stages in order and persists the results.  The only public
entry-point is :func:`ingest`; a thin CLI is available via
``python -m stage1_ingestion.pipeline``.
"""

from __future__ import annotations

import dataclasses
from datetime import datetime, timezone
from pathlib import Path

from stage1_ingestion.chunking import chunk_paragraphs
from stage1_ingestion.errors import EmptyDocumentError
from stage1_ingestion.extraction import extract_blocks
from stage1_ingestion.furniture import remove_furniture
from stage1_ingestion.hashing import add_hashes
from stage1_ingestion.models import Manifest, PipelineConfig
from stage1_ingestion.normalization import normalize_blocks
from stage1_ingestion.reading_order import order_blocks
from stage1_ingestion.store import save_document
from stage1_ingestion.structure import tag_sections

PIPELINE_VERSION = "0.1.0"


def ingest(
    pdf_path: str | Path,
    doc_id: str,
    out_dir: str | Path,
    *,
    config: PipelineConfig | None = None,
) -> Manifest:
    """Run the full ingestion pipeline and persist the results.

    Stages (in order):

    1. :func:`~stage1_ingestion.extraction.extract_blocks`
    2. :func:`~stage1_ingestion.reading_order.order_blocks`
    3. :func:`~stage1_ingestion.furniture.remove_furniture`
    4. :func:`~stage1_ingestion.normalization.normalize_blocks`
    5. :func:`~stage1_ingestion.structure.tag_sections`
    6. :func:`~stage1_ingestion.chunking.chunk_paragraphs`
    7. :func:`~stage1_ingestion.hashing.add_hashes`
    8. :func:`~stage1_ingestion.store.save_document`

    Args:
        pdf_path: Path to the source PDF.
        doc_id: Identifier for this document (used as the file-name prefix).
        out_dir: Directory to write output files into (created if absent).
        config: Tunable pipeline parameters (defaults to ``PipelineConfig()``).

    Returns:
        The :class:`~stage1_ingestion.models.Manifest` written alongside the chunks.

    Raises:
        EmptyDocumentError: source file is zero bytes.
        CorruptDocumentError: PyMuPDF could not parse the file.
        EncryptedDocumentError: file is password-protected.
    """
    if config is None:
        config = PipelineConfig()
    pdf_path = Path(pdf_path)
    if pdf_path.is_file() and pdf_path.stat().st_size == 0:
        raise EmptyDocumentError(f"PDF is empty: {pdf_path}")

    blocks = extract_blocks(pdf_path)
    blocks = order_blocks(blocks)
    blocks = remove_furniture(blocks, min_page_fraction=config.min_page_fraction)
    blocks = normalize_blocks(blocks)
    blocks = tag_sections(blocks, heading_size_ratio=config.heading_size_ratio)
    chunks = chunk_paragraphs(
        blocks,
        doc_id,
        gap_ratio=config.gap_ratio,
        merge_across_pages=config.merge_across_pages,
    )
    chunks = add_hashes(chunks)

    manifest = Manifest(
        doc_id=doc_id,
        source_path=str(pdf_path),
        pipeline_version=PIPELINE_VERSION,
        config=dataclasses.asdict(config),
        chunk_count=len(chunks),
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    save_document(chunks, manifest, out_dir)
    return manifest


def main() -> None:
    """CLI entry point (``python -m stage1_ingestion.pipeline`` / ``pdf-diff-ingest``)."""
    import argparse
    import sys

    _DEFAULTS = PipelineConfig()

    parser = argparse.ArgumentParser(
        prog="python -m stage1_ingestion.pipeline",
        description="Ingest a PDF into the chunk store.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("pdf", metavar="PDF", help="Path to the source PDF.")
    parser.add_argument("--doc-id", required=True, help="Document identifier.")
    parser.add_argument("--out", required=True, metavar="DIR", help="Output directory.")
    parser.add_argument(
        "--min-page-fraction",
        type=float,
        default=_DEFAULTS.min_page_fraction,
        metavar="F",
        help="Furniture detection threshold.",
    )
    parser.add_argument(
        "--heading-size-ratio",
        type=float,
        default=_DEFAULTS.heading_size_ratio,
        metavar="R",
        help="Heading font-size ratio relative to median body size.",
    )
    parser.add_argument(
        "--gap-ratio",
        type=float,
        default=_DEFAULTS.gap_ratio,
        metavar="R",
        help="Paragraph-gap threshold multiplier.",
    )
    parser.add_argument(
        "--no-merge-across-pages",
        action="store_true",
        help="Disable paragraph merging across page boundaries.",
    )

    args = parser.parse_args()
    cfg = PipelineConfig(
        min_page_fraction=args.min_page_fraction,
        heading_size_ratio=args.heading_size_ratio,
        gap_ratio=args.gap_ratio,
        merge_across_pages=not args.no_merge_across_pages,
    )
    m = ingest(args.pdf, args.doc_id, args.out, config=cfg)
    print(f"Ingested {m.chunk_count} chunks → {args.out}", file=sys.stdout)


if __name__ == "__main__":
    main()
