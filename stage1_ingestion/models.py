"""Shared data model for the ingestion pipeline."""

from dataclasses import dataclass, field


@dataclass
class Block:
    """A raw text block extracted from a single page.

    Coordinates are stored exactly as PyMuPDF's ``get_text("dict")`` returns
    them: screen convention — origin at the top-left, y increasing downward.
    Downstream stages (reading order, chunk-gap heuristics) rely on this.
    """

    page_no: int                          # 0-based page index
    block_no: int                         # original block order within the page
    bbox: tuple[float, float, float, float]  # (x0, y0, x1, y1)
    text: str
    font_size: float
    is_bold: bool
    # Set by the section-tagging stage, not extraction:
    is_heading: bool = False
    section_path: tuple[str, ...] = field(default_factory=tuple)


@dataclass
class Chunk:
    """A single normalized paragraph-level unit ready for comparison.

    char_start / char_end are byte offsets into the *normalized* text of this
    chunk (i.e. 0 and len(text) for a standalone paragraph), reserved for
    future sub-chunk diffing.
    """

    doc_id: str
    index: int             # 0-based ordinal within the document
    text: str              # normalized paragraph text
    section_path: tuple[str, ...]
    page_no: int           # page where the paragraph starts (0-based)
    char_start: int
    char_end: int
    content_hash: str = ""  # populated by the hashing stage


@dataclass
class Manifest:
    """Document-level metadata written alongside the chunk store.

    created_at is the only place a timestamp may appear; it must never be
    incorporated into chunk text or hashes (determinism requirement).
    """

    doc_id: str
    source_path: str
    pipeline_version: str
    config: dict
    chunk_count: int
    created_at: str   # ISO-8601, e.g. "2026-06-08T12:00:00Z"


@dataclass
class PipelineConfig:
    """Tunable parameters that control heuristic thresholds across stages."""

    # A block whose height is less than this fraction of the median body-text
    # line height is considered a furniture candidate (header/footer).
    min_page_fraction: float = 0.5

    # A block whose font size exceeds median_body_size * this ratio is
    # classified as a heading.
    heading_size_ratio: float = 1.15

    # Vertical gap exceeding median_line_gap * this ratio signals a paragraph
    # boundary.
    gap_ratio: float = 1.5

    # When True, a paragraph may span a page turn if the gap heuristic does
    # not fire at the page boundary.
    merge_across_pages: bool = True
