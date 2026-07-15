"""Drive Stages 1 → 2 → 3 in-process for two PDFs, with progress reporting.

The web app hands two uploaded PDFs to :func:`run_pipeline`, which ingests both,
scores, and adjudicates them into one run directory and returns a rendered
:class:`~stage4_review.view.DiffView` (plus HTML and the diff.json path).  A ``progress``
callback is invoked at each phase boundary so the UI can stream status; the
adjudication phase reports how many LLM packages it is about to work through,
since that is the slow part (a few seconds per package on the local 12B model).

Everything runs against the same local, keyless servers the CLI uses; the two
endpoints come from :class:`~stage4_review.config.Stage4Config`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from stage1_ingestion.pipeline import ingest
from stage1_ingestion.store import load_document
from stage2_scoring.config import ApiClientConfig, ScoringConfig
from stage2_scoring.pipeline import score
from stage2_scoring.route import read_result as read_scoring_result
from stage2_scoring.route import result_filename as scoring_filename
from stage3_adjudication.config import Stage3Config
from stage3_adjudication.pipeline import adjudicate
from stage4_review.config import EMBEDDINGGEMMA_PROMPT, Stage4Config
from stage4_review.render import render_html
from stage4_review.view import DiffView, build_view

# A progress sink: (phase_key, human_message, extra_detail_dict).
ProgressFn = Callable[[str, str, dict], None]

# Fixed doc ids inside a run directory — each run is isolated, so no collision.
_ORIG_ID = "orig"
_REV_ID = "rev"


@dataclass
class PipelineOutcome:
    """What a completed run yields."""

    view: DiffView
    html: str
    diff_path: Path
    run_dir: Path


def _noop(phase: str, message: str, detail: dict) -> None:  # pragma: no cover
    pass


def _scoring_config(cfg: Stage4Config, store: Path) -> ScoringConfig:
    return ScoringConfig(
        embedder_backend="api",
        api=ApiClientConfig(api_base_url=cfg.embed_base_url, require_api_key=False),
        embedding_model=cfg.embed_model,
        embedding_prompt=EMBEDDINGGEMMA_PROMPT,
        store_dir=str(store),
        out_dir=str(store),
    )


def _stage3_config(cfg: Stage4Config, store: Path) -> Stage3Config:
    return Stage3Config(
        # A local 12B adjudicator can take tens of seconds per call — keep the
        # generous per-attempt timeout the Stage-3 default uses (not the 30s
        # embedder default), or long packages would spuriously time out.
        api=ApiClientConfig(
            api_base_url=cfg.llm_base_url,
            require_api_key=False,
            request_timeout=120.0,
        ),
        store_dir=str(store),
        out_dir=str(store),
    )


def run_pipeline(
    original_pdf: str | Path,
    revision_pdf: str | Path,
    run_dir: str | Path,
    *,
    config: Stage4Config | None = None,
    progress: ProgressFn | None = None,
) -> PipelineOutcome:
    """Ingest, score, and adjudicate two PDFs into *run_dir*; render the result.

    Args:
        original_pdf / revision_pdf: paths to the two source PDFs.
        run_dir: an (ideally fresh) directory to hold the stores + diff.json.
        config: Stage-4 knobs (server endpoints, model ids); defaults to
            ``Stage4Config()``.
        progress: optional ``(phase, message, detail)`` sink for UI streaming.

    Returns:
        A :class:`PipelineOutcome` with the rendered view, HTML, and paths.
    """
    if config is None:
        config = Stage4Config()
    emit = progress or _noop
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1 — ingest both documents.
    emit("ingest", "Ingesting original PDF…", {"doc": _ORIG_ID})
    ingest(original_pdf, _ORIG_ID, run_dir)
    emit("ingest", "Ingesting revision PDF…", {"doc": _REV_ID})
    ingest(revision_pdf, _REV_ID, run_dir)

    # Stage 2 — hash match + embed residuals + pair.
    emit("score", "Scoring (embedding & pairing)…", {})
    score(_ORIG_ID, _REV_ID, config=_scoring_config(config, run_dir),
          store_dir=run_dir, out_dir=run_dir)

    # Peek at the scoring result so we can tell the UI how much LLM work is coming.
    scoring = read_scoring_result(run_dir / scoring_filename(_ORIG_ID, _REV_ID))
    package_count = len(scoring.verify_packages) + len(scoring.select_packages)

    # Stage 3 — adjudicate every deferred package with the LLM.
    emit("adjudicate",
         f"Adjudicating {package_count} package(s) with the language model…",
         {"packages": package_count})
    result, diff_path = adjudicate(
        _ORIG_ID, _REV_ID, config=_stage3_config(config, run_dir),
        store_dir=run_dir, out_dir=run_dir,
    )

    # Render.
    emit("render", "Building the diff view…", {})
    original_chunks, _ = load_document(run_dir, _ORIG_ID)
    revision_chunks, _ = load_document(run_dir, _REV_ID)
    view = build_view(result, original_chunks, revision_chunks)
    html = render_html(view)

    assert diff_path is not None  # adjudicate(write=True) always returns a path
    emit("done", "Done.", {"stats": dict(result.stats)})
    return PipelineOutcome(view=view, html=html, diff_path=diff_path, run_dir=run_dir)
