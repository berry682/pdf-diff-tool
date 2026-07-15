"""Assemble and persist the single Stage-3 :class:`AdjudicationResult`.

Folds two inputs into the final diff:

* the **Stage-2 final buckets** carried over verbatim (never re-litigated):
  ``unchanged`` exact-hash pairs (``source="hash"``) and the floor-based
  ``added``/``removed`` orphans (``source="scoring"``), and
* the **adjudicated changes** from :mod:`stage3_adjudication.adjudicate` (``source="llm"``).

A single reconciliation pass dedupes any chunk claimed by more than one package
(the Stage-2 "no reconciliation" design lets a chunk be a candidate in several
packages): a chunk may appear in at most one matched pair and, if matched, never
also as an orphan.  Matched pairs win over orphans; exact-hash pairs win over LLM
pairs.  Dropped duplicates are counted in ``stats``.

Serialization matches Stages 1/2 (:func:`stage1_ingestion.store.save_document`):
``json.dump`` with ``sort_keys=True``, ``ensure_ascii=False``, ``indent=2`` and
``created_at`` as the only timestamp.
"""

from __future__ import annotations

import dataclasses
import json
from datetime import datetime, timezone
from pathlib import Path

from stage2_scoring.types import ScoringResult
from stage3_adjudication.config import Stage3Config
from stage3_adjudication.types import (
    LABEL_ADDED,
    LABEL_CHANGED,
    LABEL_REMOVED,
    LABEL_UNCHANGED,
    SOURCE_HASH,
    SOURCE_SCORING,
    AdjudicationResult,
    Change,
    PackageVerdict,
)

def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _carry_over_stage2(scoring: ScoringResult) -> list[Change]:
    """Turn the Stage-2 final buckets into :class:`Change` records.

    Exact-hash ``unchanged`` pairs (no text stored — the two sides are identical)
    and the floor-based ``added``/``removed`` orphans (which carry their text).
    """
    changes: list[Change] = []
    for mp in scoring.unchanged:
        changes.append(Change(
            label=LABEL_UNCHANGED, source=SOURCE_HASH,
            original_index=mp.original_index, revision_index=mp.revision_index,
        ))
    for v in scoring.removed:
        changes.append(Change(
            label=LABEL_REMOVED, source=SOURCE_SCORING,
            original_index=v.index, original_text=v.text,
        ))
    for v in scoring.added:
        changes.append(Change(
            label=LABEL_ADDED, source=SOURCE_SCORING,
            revision_index=v.index, revision_text=v.text,
        ))
    return changes


def _is_pair(c: Change) -> bool:
    return c.original_index is not None and c.revision_index is not None


def _demote_to_orphan(c: Change, side: str) -> Change:
    """Turn one side of a conflicting pair into a standalone orphan Change.

    ``side="orig"`` → ``removed`` (original chunk); ``side="rev"`` → ``added``
    (revision chunk).  Keeps the pair's provenance (source/package/reason) so the
    demotion is traceable.
    """
    if side == "orig":
        return Change(LABEL_REMOVED, c.source, original_index=c.original_index,
                      original_text=c.original_text, package_id=c.package_id,
                      reason=c.reason)
    return Change(LABEL_ADDED, c.source, revision_index=c.revision_index,
                  revision_text=c.revision_text, package_id=c.package_id,
                  reason=c.reason)


def _reconcile(changes: list[Change]) -> tuple[dict[str, list[Change]], int]:
    """Dedupe conflicting claims; return ``(buckets_by_label, dropped_count)``.

    Each chunk index (per side) may be claimed once.  Matched pairs are processed
    before orphans, so a matched chunk suppresses any orphan record for it.  When a
    pair conflicts (one side already claimed), its *free* side is demoted to an
    orphan rather than dropped — so no residual chunk ever silently vanishes from
    the diff (completeness).  ``dropped_count`` counts records that could not stand
    as-is (conflicting pairs demoted + fully-redundant orphans skipped).
    """
    def _rank(c: Change) -> tuple:
        pair = _is_pair(c)
        # Priority: exact-hash pairs, then LLM pairs; among orphans the
        # machine-certain (scoring) ones before LLM ones.  Lower sorts earlier.
        if pair:
            source_rank = 0 if c.source == SOURCE_HASH else 1
        else:
            source_rank = 0 if c.source == SOURCE_SCORING else 1
        # pairs (0) before orphans (1); then by source; then — when two pairs
        # conflict over a shared side — the higher-confidence pair wins (a weaker
        # select match must never evict a stronger verify one just for having a
        # lower index); finally stable by indices.  ``-cosine`` sorts higher cosine
        # earlier; a pair with no cosine (e.g. hash) is already ordered by source.
        return (
            0 if pair else 1,
            source_rank,
            -(c.cosine if c.cosine is not None else 0.0),
            c.original_index if c.original_index is not None else 1 << 30,
            c.revision_index if c.revision_index is not None else 1 << 30,
        )

    claimed_orig: set[int] = set()
    claimed_rev: set[int] = set()
    buckets: dict[str, list[Change]] = {
        LABEL_UNCHANGED: [], LABEL_CHANGED: [], LABEL_ADDED: [], LABEL_REMOVED: [],
    }
    dropped = 0

    for c in sorted(changes, key=_rank):
        oi, ri = c.original_index, c.revision_index
        if _is_pair(c):
            o_free = oi not in claimed_orig
            r_free = ri not in claimed_rev
            if o_free and r_free:
                claimed_orig.add(oi)
                claimed_rev.add(ri)
                buckets[c.label].append(c)
                continue
            # Conflict: the pair can't stand. Demote each still-free side to an
            # orphan so the chunk still appears somewhere. (At most one side is
            # free here — if both were free we would have kept the pair.)
            dropped += 1
            if o_free:
                claimed_orig.add(oi)
                buckets[LABEL_REMOVED].append(_demote_to_orphan(c, "orig"))
            if r_free:
                claimed_rev.add(ri)
                buckets[LABEL_ADDED].append(_demote_to_orphan(c, "rev"))
            continue
        # Orphan: keep unless its chunk is already claimed (e.g. by a matched pair).
        if oi is not None:
            if oi in claimed_orig:
                dropped += 1
                continue
            claimed_orig.add(oi)
        elif ri is not None:
            if ri in claimed_rev:
                dropped += 1
                continue
            claimed_rev.add(ri)
        buckets[c.label].append(c)

    # Stable, deterministic ordering within each bucket.
    for bucket in buckets.values():
        bucket.sort(key=lambda c: (
            c.original_index if c.original_index is not None else 1 << 30,
            c.revision_index if c.revision_index is not None else 1 << 30,
        ))
    return buckets, dropped


def build_result(
    scoring: ScoringResult,
    adjudicated: list[Change],
    verdicts: list[PackageVerdict],
    config: Stage3Config,
    created_at: str | None = None,
) -> AdjudicationResult:
    """Merge Stage-2 finals + adjudicated changes into one :class:`AdjudicationResult`."""
    result = AdjudicationResult.empty(
        original_doc_id=scoring.original_doc_id,
        revision_doc_id=scoring.revision_doc_id,
        config=dataclasses.asdict(config),
        created_at=created_at if created_at is not None else _utc_now_iso(),
    )

    all_changes = _carry_over_stage2(scoring) + list(adjudicated)
    buckets, dropped = _reconcile(all_changes)

    result.unchanged = buckets[LABEL_UNCHANGED]
    result.changed = buckets[LABEL_CHANGED]
    result.added = buckets[LABEL_ADDED]
    result.removed = buckets[LABEL_REMOVED]
    result.verdicts = list(verdicts)

    n_verify = sum(1 for v in verdicts if v.kind == "verify")
    n_select = sum(1 for v in verdicts if v.kind == "select")
    result.stats = {
        "unchanged": len(result.unchanged),
        "changed": len(result.changed),
        "added": len(result.added),
        "removed": len(result.removed),
        "packages_adjudicated": len(verdicts),
        "verify_packages": n_verify,
        "select_packages": n_select,
        "verdicts_from_cache": sum(1 for v in verdicts if v.from_cache),
        "reconciled_conflicts": dropped,
    }
    return result


def result_filename(original_doc_id: str, revision_doc_id: str) -> str:
    """Deterministic filename for the final diff, keyed by the two document ids."""
    return f"{original_doc_id}__{revision_doc_id}.diff.json"


def write_result(result: AdjudicationResult, out_dir: str | Path) -> Path:
    """Write *result* as a single JSON file under *out_dir* (created if absent)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / result_filename(result.original_doc_id, result.revision_doc_id)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(result.to_dict(), fh, sort_keys=True, ensure_ascii=False, indent=2)
    return path


def read_result(path: str | Path) -> AdjudicationResult:
    """Read back a result written by :func:`write_result`."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        return AdjudicationResult.from_dict(json.load(fh))
