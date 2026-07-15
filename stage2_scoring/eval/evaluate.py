"""Score the pipeline against synthetic ground truth.

Runs the *full* Stage-2 pipeline on an ``(original, synthetic revision)`` pair
(see :mod:`stage2_scoring.eval.synth`) and compares the resulting
:class:`~stage2_scoring.types.ScoringResult` to the known ground truth, reporting:

* **precision / recall** for the four certain categories — ``unchanged``,
  ``added``, ``removed``, ``changed`` — scored per chunk (each chunk on each
  side contributes one predicted label and one true label), and
* **changes_misbucketed_as_addremove** — the number of truly-*changed* chunks that
  the pipeline classified as ``added`` or ``removed`` instead.  A change becomes an
  orphan exactly when its best cross-side cosine fell below the floor, so this
  single number is the primary signal for calibrating ``floor`` (too high → this
  rises).

Predicted label per chunk (derived from the result buckets):

* ``unchanged`` — chunk appears in an ``unchanged`` (exact-hash) pair.
* ``changed``   — chunk is the source of a ``verify``/``select`` package, OR is
  the candidate of a ``verify`` package.  (A package means "matched to a
  cross-side neighbour, decision deferred to the LLM" — i.e. *not* an orphan —
  so for the floor signal it counts as a detected change, not an add/remove.)
* ``added`` / ``removed`` — chunk appears in the corresponding orphan bucket.

The evaluator accepts any :class:`~stage2_scoring.embed.Embedder`: pass one explicitly
(tests inject an ``ApiEmbedder`` bound to the live server) or ``None`` to let the
pipeline build the configured ``ApiEmbedder``.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from stage1_ingestion.models import Chunk, Manifest
from stage1_ingestion.store import save_document
from stage2_scoring.config import ScoringConfig
from stage2_scoring.embed import Embedder
from stage2_scoring.eval.synth import GroundTruth
from stage2_scoring.pipeline import score
from stage2_scoring.types import ScoringResult

# The four certain categories we score (packages are folded into "changed").
_CATEGORIES = ("unchanged", "added", "removed", "changed")


@dataclass
class Metric:
    """Precision/recall for one category, with the raw confusion counts."""

    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom else 0.0

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom else 0.0


@dataclass
class EvalReport:
    """Full evaluation outcome."""

    metrics: dict[str, Metric] = field(default_factory=dict)
    changes_misbucketed_as_addremove: int = 0
    n_original: int = 0
    n_revision: int = 0
    embedder_name: str = ""


# ---------------------------------------------------------------------------
# Predicted / true label derivation
# ---------------------------------------------------------------------------

def _predicted_labels(
    result: ScoringResult,
) -> tuple[dict[int, str], dict[int, str]]:
    """Map every residual/match chunk to its predicted category, per side.

    Returns ``(orig_pred, rev_pred)`` keyed by Stage-1 chunk index.  Chunks that
    were exact-hash-matched land in ``unchanged``; everything else comes from the
    pairing buckets.
    """
    orig: dict[int, str] = {}
    rev: dict[int, str] = {}

    for mp in result.unchanged:
        orig[mp.original_index] = "unchanged"
        rev[mp.revision_index] = "unchanged"

    # Packages = matched-but-deferred -> "changed" for the source chunk, and for
    # a verify package's single candidate (the cross-side counterpart) too.
    for pkg in (*result.verify_packages, *result.select_packages):
        if pkg.source_doc_id == result.original_doc_id:
            orig.setdefault(pkg.source_index, "changed")
        else:
            rev.setdefault(pkg.source_index, "changed")
    for pkg in result.verify_packages:
        for cand in pkg.candidates:
            if cand.doc_id == result.original_doc_id:
                orig.setdefault(cand.index, "changed")
            else:
                rev.setdefault(cand.index, "changed")

    for v in result.removed:
        orig.setdefault(v.index, "removed")
    for v in result.added:
        rev.setdefault(v.index, "added")

    return orig, rev


def _true_labels(gt: GroundTruth) -> tuple[dict[int, str], dict[int, str]]:
    """Map every chunk to its true category, per side, from the ground truth."""
    orig: dict[int, str] = {}
    rev: dict[int, str] = {}
    for oi, ri in gt.unchanged_pairs:
        orig[oi] = "unchanged"
        rev[ri] = "unchanged"
    for oi, ri in gt.changed_pairs:
        orig[oi] = "changed"
        rev[ri] = "changed"
    for ri in gt.added:
        rev[ri] = "added"
    for oi in gt.removed:
        orig[oi] = "removed"
    return orig, rev


def compute_metrics(
    result: ScoringResult,
    gt: GroundTruth,
    n_original: int,
    n_revision: int,
    embedder_name: str = "",
) -> EvalReport:
    """Score ``result`` against ``gt`` (pure; no pipeline run).

    Each chunk on each side contributes one ``(true, predicted)`` comparison.  A
    chunk with no predicted label (should not happen for a complete result) is
    treated as predicted ``""``, which simply counts as a miss for its true class.
    """
    true_o, true_r = _true_labels(gt)
    pred_o, pred_r = _predicted_labels(result)

    metrics = {c: Metric() for c in _CATEGORIES}
    misbucketed = 0

    # Walk both sides; a chunk index present in either truth or prediction counts.
    for true_map, pred_map, n in (
        (true_o, pred_o, n_original),
        (true_r, pred_r, n_revision),
    ):
        for idx in range(n):
            t = true_map.get(idx)
            p = pred_map.get(idx)
            if t is None and p is None:
                continue
            for c in _CATEGORIES:
                if t == c and p == c:
                    metrics[c].tp += 1
                elif p == c and t != c:
                    metrics[c].fp += 1
                elif t == c and p != c:
                    metrics[c].fn += 1
            # Calibration signal: a true change that became an orphan.
            if t == "changed" and p in ("added", "removed"):
                misbucketed += 1

    return EvalReport(
        metrics=metrics,
        changes_misbucketed_as_addremove=misbucketed,
        n_original=n_original,
        n_revision=n_revision,
        embedder_name=embedder_name,
    )


# ---------------------------------------------------------------------------
# Running the pipeline
# ---------------------------------------------------------------------------

def _persist(out_dir: Path, doc_id: str, chunks: list[Chunk]) -> None:
    """Save a chunk list to a Stage-1-style store so the pipeline can load it."""
    manifest = Manifest(
        doc_id=doc_id,
        source_path=f"{doc_id}.synthetic",
        pipeline_version="eval",
        config={},
        chunk_count=len(chunks),
        created_at="1970-01-01T00:00:00+00:00",  # fixed; never enters a hash
    )
    save_document(chunks, manifest, out_dir)


def evaluate(
    original: list[Chunk],
    revision: list[Chunk],
    gt: GroundTruth,
    *,
    config: ScoringConfig | None = None,
    embedder: Embedder | None = None,
) -> EvalReport:
    """Run the full pipeline on ``(original, revision)`` and score it vs ``gt``.

    The two documents are written to a throwaway store and consumed by
    :func:`stage2_scoring.pipeline.score`, so this exercises the real load->...->route
    path end to end.  ``embedder`` selects the backend (``None`` builds the
    configured :class:`~stage2_scoring.embed.ApiEmbedder`; tests inject one bound to the
    live embedding server).

    NOTE: ``floor`` is specific to the embedding model, because the cosine
    distribution — and therefore the floor — is model-dependent.  Calibrate it
    against the same live model used here.
    """
    if config is None:
        config = ScoringConfig()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        _persist(tmp_dir, original[0].doc_id, original)
        _persist(tmp_dir, revision[0].doc_id, revision)
        result, _ = score(
            original[0].doc_id,
            revision[0].doc_id,
            config=config,
            store_dir=tmp_dir,
            out_dir=tmp_dir,
            embedder=embedder,
            created_at="1970-01-01T00:00:00+00:00",
        )
    return compute_metrics(
        result, gt, len(original), len(revision),
        embedder_name=type(embedder).__name__ if embedder is not None else "default",
    )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def format_report(report: EvalReport, config: ScoringConfig) -> str:
    """Render an :class:`EvalReport` as a human-readable text block."""
    lines = [
        "Stage-2 evaluation report",
        "=" * 52,
        f"embedder            : {report.embedder_name}",
        f"original / revision : {report.n_original} / {report.n_revision} chunks",
        f"thresholds          : floor={config.floor} top_k={config.top_k}",
        "-" * 52,
        f"{'category':<12}{'precision':>11}{'recall':>9}"
        f"{'tp':>5}{'fp':>5}{'fn':>5}",
    ]
    for c in _CATEGORIES:
        m = report.metrics[c]
        lines.append(
            f"{c:<12}{m.precision:>11.3f}{m.recall:>9.3f}"
            f"{m.tp:>5}{m.fp:>5}{m.fn:>5}"
        )
    lines += [
        "-" * 52,
        f"true changes mis-bucketed as add/remove : "
        f"{report.changes_misbucketed_as_addremove}",
        "  (calibration signal: raise recall of 'changed' by LOWERING the floor)",
    ]
    return "\n".join(lines)


def _main() -> None:
    import argparse

    from stage2_scoring.eval.synth import SynthConfig, build_original, synthesize_revision

    parser = argparse.ArgumentParser(
        prog="python -m stage2_scoring.eval.evaluate",
        description="Generate a synthetic revision and evaluate Stage-2 against it.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--n", type=int, default=24, help="Original document size.")
    parser.add_argument("--insert", type=int, default=3)
    parser.add_argument("--delete", type=int, default=2)
    parser.add_argument("--modify", type=int, default=5)
    parser.add_argument("--move", type=int, default=2)
    parser.add_argument("--edit-size", type=float, default=0.25,
                        help="Fraction of tokens changed per modify.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--floor", type=float, default=ScoringConfig().floor)
    args = parser.parse_args()

    original = build_original(args.n, doc_id="orig", seed=args.seed)
    synth_cfg = SynthConfig(
        n_insert=args.insert, n_delete=args.delete, n_modify=args.modify,
        n_move=args.move, edit_size=args.edit_size, seed=args.seed,
    )
    revision, gt = synthesize_revision(original, "rev", config=synth_cfg)

    cfg = ScoringConfig(floor=args.floor)
    # embedder=None -> the pipeline builds the configured live ApiEmbedder.
    report = evaluate(original, revision, gt, config=cfg, embedder=None)
    print(format_report(report, cfg))


if __name__ == "__main__":
    _main()
