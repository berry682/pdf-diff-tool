"""Build the display model consumed by the renderer.

A :class:`~stage3_adjudication.types.AdjudicationResult` is *bucketed* (four flat lists by
label) and, for machine-certain ``unchanged`` pairs, carries no text — the text
lives in the Stage-1 chunk store, and no record carries its section path.  This
module reshapes that into a :class:`DiffView`: the diff **grouped by document
section, in reading order**, with every item's text and section path hydrated
from the store and every ``changed`` pair pre-diffed at word level.

The output is plain data (no HTML, no server types) so it is trivially testable
and reused by both the static report and the live web app.

Section assignment: a two-sided item (``changed``/``unchanged``) is filed under
its **revision** section; an ``added`` under its revision section; a ``removed``
under its **original** section (it has no revision side).  Ordering — both of the
sections and of items within a section — follows the revision index where present
and falls back to the original index, which places removed items sensibly among
their neighbours without needing the full pairing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from stage1_ingestion.models import Chunk
from stage3_adjudication.types import (
    LABEL_ADDED,
    LABEL_CHANGED,
    LABEL_REMOVED,
    LABEL_UNCHANGED,
    AdjudicationResult,
    Change,
)
from stage4_review.worddiff import Segment, word_diff

# Labels other than these count as "activity" in a section (drives collapsing).
_CHANGED_LABELS = (LABEL_CHANGED, LABEL_ADDED, LABEL_REMOVED)

# A very large sentinel so an item missing both indices sorts to the end rather
# than crashing the sort (should not happen — every Change has at least one side).
_END = float("inf")


@dataclass
class DiffItem:
    """One diff record, hydrated and ready to render."""

    label: str                 # unchanged | changed | added | removed
    source: str                # hash | scoring | llm  (provenance / certainty)
    reason: str | None         # the LLM's justification, when source == "llm"
    cosine: float | None       # pair similarity, when known
    original_index: int | None
    revision_index: int | None
    original_text: str | None
    revision_text: str | None
    # Populated only for ``changed`` pairs (side-by-side word highlighting):
    original_segments: list[Segment] | None = None
    revision_segments: list[Segment] | None = None


@dataclass
class SectionGroup:
    """All diff items filed under one document section, in reading order."""

    section_path: tuple[str, ...]   # full path incl. the doc-title root
    heading: str                    # display heading (last path element)
    breadcrumb: tuple[str, ...]     # ancestor headings between root and heading
    items: list[DiffItem] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)  # per-label totals

    @property
    def changed_count(self) -> int:
        """Number of items in this section that represent an actual change."""
        return sum(self.counts.get(lbl, 0) for lbl in _CHANGED_LABELS)


@dataclass
class DiffView:
    """The whole diff, grouped by section and ready for the renderer."""

    original_doc_id: str
    revision_doc_id: str
    doc_title: str
    created_at: str
    stats: dict
    sections: list[SectionGroup] = field(default_factory=list)

    @property
    def total_counts(self) -> dict[str, int]:
        totals: dict[str, int] = {}
        for section in self.sections:
            for label, n in section.counts.items():
                totals[label] = totals.get(label, 0) + n
        return totals


def _index_chunks(chunks: list[Chunk]) -> dict[int, Chunk]:
    return {c.index: c for c in chunks}


def _hydrate_text(
    change: Change,
    orig_by_index: dict[int, Chunk],
    rev_by_index: dict[int, Chunk],
) -> tuple[str | None, str | None]:
    """Return ``(original_text, revision_text)``, filling gaps from the store.

    Hash-``unchanged`` records carry no text (the two sides are identical); pull it
    from whichever store the record's index points at.
    """
    orig_text = change.original_text
    if orig_text is None and change.original_index is not None:
        chunk = orig_by_index.get(change.original_index)
        orig_text = chunk.text if chunk is not None else None

    rev_text = change.revision_text
    if rev_text is None and change.revision_index is not None:
        chunk = rev_by_index.get(change.revision_index)
        rev_text = chunk.text if chunk is not None else None

    return orig_text, rev_text


def _section_for(
    change: Change,
    orig_by_index: dict[int, Chunk],
    rev_by_index: dict[int, Chunk],
) -> tuple[str, ...]:
    """The section path this change is filed under (revision side preferred)."""
    if change.revision_index is not None:
        chunk = rev_by_index.get(change.revision_index)
        if chunk is not None:
            return chunk.section_path
    if change.original_index is not None:
        chunk = orig_by_index.get(change.original_index)
        if chunk is not None:
            return chunk.section_path
    return ()


def _sort_position(change: Change) -> float:
    """Reading-order key: revision index if present, else the original index."""
    if change.revision_index is not None:
        return float(change.revision_index)
    if change.original_index is not None:
        return float(change.original_index)
    return _END


def build_view(
    result: AdjudicationResult,
    original_chunks: list[Chunk],
    revision_chunks: list[Chunk],
) -> DiffView:
    """Assemble a :class:`DiffView` from a Stage-3 result and its Stage-1 stores."""
    orig_by_index = _index_chunks(original_chunks)
    rev_by_index = _index_chunks(revision_chunks)

    # Bucket -> flat pass, remembering each item's reading position for ordering.
    grouped: dict[tuple[str, ...], SectionGroup] = {}
    group_order: dict[tuple[str, ...], float] = {}
    item_pos: dict[int, float] = {}  # id(item) -> position (stable within a run)

    all_changes: list[Change] = (
        list(result.unchanged)
        + list(result.changed)
        + list(result.added)
        + list(result.removed)
    )

    for change in all_changes:
        orig_text, rev_text = _hydrate_text(change, orig_by_index, rev_by_index)
        item = DiffItem(
            label=change.label,
            source=change.source,
            reason=change.reason,
            cosine=change.cosine,
            original_index=change.original_index,
            revision_index=change.revision_index,
            original_text=orig_text,
            revision_text=rev_text,
        )
        if change.label == LABEL_CHANGED and orig_text is not None and rev_text is not None:
            item.original_segments, item.revision_segments = word_diff(orig_text, rev_text)

        section_path = _section_for(change, orig_by_index, rev_by_index)
        position = _sort_position(change)
        item_pos[id(item)] = position

        group = grouped.get(section_path)
        if group is None:
            heading = section_path[-1] if section_path else "(untitled)"
            breadcrumb = section_path[1:-1] if len(section_path) > 2 else ()
            group = SectionGroup(
                section_path=section_path, heading=heading, breadcrumb=breadcrumb
            )
            grouped[section_path] = group
            group_order[section_path] = position
        else:
            group_order[section_path] = min(group_order[section_path], position)

        group.items.append(item)
        group.counts[change.label] = group.counts.get(change.label, 0) + 1

    # Order sections by first appearance, and items within each by reading order.
    ordered_paths = sorted(grouped, key=lambda p: (group_order[p], p))
    sections: list[SectionGroup] = []
    for path in ordered_paths:
        group = grouped[path]
        group.items.sort(key=lambda it: item_pos[id(it)])
        sections.append(group)

    doc_title = ""
    for path in ordered_paths:
        if path:
            doc_title = path[0]
            break

    return DiffView(
        original_doc_id=result.original_doc_id,
        revision_doc_id=result.revision_doc_id,
        doc_title=doc_title,
        created_at=result.created_at,
        stats=dict(result.stats),
        sections=sections,
    )
