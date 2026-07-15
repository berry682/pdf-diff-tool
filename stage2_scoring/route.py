"""Assemble and persist the single Stage-2 :class:`ScoringResult`.

This module is the join point of the stage: it takes the two upstream outputs —

* the **hash-match** output (:func:`stage2_scoring.hash_match.match_by_hash`):
  ``unchanged`` pairs plus the residual chunks left on each side, and
* the **pairing** output (:func:`stage2_scoring.pairing.pair_residuals`):
  ``added``/``removed`` orphan verdicts, the ``verify``/``select`` LLM packages,
  and the boundary-suspect counters —

and folds them into one :class:`~stage2_scoring.types.ScoringResult`: every bucket
filled, a ``stats`` block of counters computed, the :class:`ScoringConfig`
snapshot and version stamped on, and the whole thing written to disk as JSON.

It mirrors Stage 1's manifest style (see :func:`stage1_ingestion.store.save_document`):
``json.dump`` with ``sort_keys=True``, ``ensure_ascii=False``, ``indent=2`` and
``created_at`` as the only timestamp — never folded into any hash or score
(decision #11/#12).  ``route`` itself does no classification; it only assembles
and counts, so it stays deterministic given deterministic inputs.
"""

from __future__ import annotations

import dataclasses
import json
from datetime import datetime, timezone
from pathlib import Path

from stage1_ingestion.models import Chunk
from stage2_scoring.config import ScoringConfig
from stage2_scoring.pairing import PairingResult
from stage2_scoring.types import MatchPair, ScoringResult


def _utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp (matches Stage 1's pipeline)."""
    return datetime.now(timezone.utc).isoformat()


def build_result(
    original_doc_id: str,
    revision_doc_id: str,
    unchanged: list[MatchPair],
    residual_original: list[Chunk],
    residual_revision: list[Chunk],
    pairing: PairingResult,
    config: ScoringConfig,
    created_at: str | None = None,
) -> ScoringResult:
    """Combine the hash-match and pairing outputs into one :class:`ScoringResult`.

    Args:
        original_doc_id: Stage-1 id of the document labeled "original".
        revision_doc_id: Stage-1 id of the document labeled "revision".
        unchanged: Exact-hash ``unchanged`` pairs from ``match_by_hash`` — the
            chunks that were never residual and so never embedded.
        residual_original: Original-side chunks left after hash matching (the
            ones that *were* embedded).  Used only for the residual counter.
        residual_revision: Revision-side residual chunks, likewise.
        pairing: The :class:`~stage2_scoring.pairing.PairingResult` over the residuals.
        config: The scoring thresholds for this run, snapshotted into the result.
        created_at: ISO-8601 timestamp; defaults to "now" in UTC.  Injectable so
            tests stay deterministic.

    Returns:
        A fully-populated :class:`ScoringResult` (buckets + counters + snapshot).
    """
    result = ScoringResult.empty(
        original_doc_id=original_doc_id,
        revision_doc_id=revision_doc_id,
        config=dataclasses.asdict(config),
        created_at=created_at if created_at is not None else _utc_now_iso(),
    )

    # --- Fill every bucket from the two upstream outputs ----------------------
    # unchanged comes from hash matching; the rest from pairing the residuals.
    result.unchanged = list(unchanged)
    result.added = list(pairing.added)
    result.removed = list(pairing.removed)
    result.verify_packages = list(pairing.verify_packages)
    result.select_packages = list(pairing.select_packages)

    # --- Boundary guard (decision #10): copy the counted-only signal across ----
    result.boundary_suspect_count = pairing.boundary_suspect_count
    result.boundary_suspect_pairs = [list(p) for p in pairing.boundary_suspect_pairs]

    # --- Counters / stats -----------------------------------------------------
    # One self-describing block; "hash_matched" is exactly the unchanged bucket
    # since hash matching is the only producer of unchanged pairs.
    result.stats = {
        "hash_matched": len(result.unchanged),
        "residual_original": len(residual_original),
        "residual_revision": len(residual_revision),
        "unchanged": len(result.unchanged),
        "added": len(result.added),
        "removed": len(result.removed),
        "verify": len(result.verify_packages),
        "select": len(result.select_packages),
        "boundary_suspect": result.boundary_suspect_count,
    }

    return result


def result_filename(original_doc_id: str, revision_doc_id: str) -> str:
    """Deterministic filename for a result, keyed by the two document ids.

    Mirrors Stage 1's ``{doc_id}.<kind>.json`` naming scheme.
    """
    return f"{original_doc_id}__{revision_doc_id}.scoring.json"


def write_result(result: ScoringResult, out_dir: str | Path) -> Path:
    """Write *result* as a single JSON file under *out_dir*.

    Serialization matches :func:`stage1_ingestion.store.save_document`: sorted keys,
    non-ASCII preserved, two-space indent.  ``created_at`` is the only timestamp
    in the payload.

    Args:
        result: The assembled result to persist.
        out_dir: Directory to write into (created if absent).

    Returns:
        Path to the written ``.scoring.json`` file.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    path = out_dir / result_filename(result.original_doc_id, result.revision_doc_id)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(
            result.to_dict(),
            fh,
            sort_keys=True,
            ensure_ascii=False,
            indent=2,
        )
    return path


def read_result(path: str | Path) -> ScoringResult:
    """Read back a result written by :func:`write_result`.

    Reconstructs the nested dataclasses via :meth:`ScoringResult.from_dict`.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        return ScoringResult.from_dict(json.load(fh))
