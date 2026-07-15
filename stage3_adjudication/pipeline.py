"""End-to-end Stage-3 (adjudication) pipeline.

Wires the stage together and persists the single result, mirroring
:mod:`stage2_scoring.pipeline`:

1. :func:`stage2_scoring.route.read_result` — load the Stage-2 ``ScoringResult``.
2. :func:`stage3_adjudication.adjudicate.adjudicate_packages` — one LLM call per verify/select
   package (cache-first), mapped to final :class:`~stage3_adjudication.types.Change` records.
3. :func:`stage3_adjudication.route.build_result` / :func:`stage3_adjudication.route.write_result` —
   merge with the Stage-2 final buckets, reconcile, and persist.

The only public entry-point is :func:`adjudicate`; a thin CLI is available via
``python -m stage3_adjudication.pipeline``.
"""

from __future__ import annotations

from pathlib import Path

from stage2_scoring.route import read_result as read_scoring_result
from stage2_scoring.route import result_filename as scoring_filename
from stage3_adjudication.adjudicate import adjudicate_packages
from stage3_adjudication.config import Stage3Config
from stage3_adjudication.llm import ChatClient
from stage3_adjudication.route import build_result, write_result
from stage3_adjudication.types import AdjudicationResult


def adjudicate(
    original_doc_id: str,
    revision_doc_id: str,
    *,
    config: Stage3Config | None = None,
    scoring_path: str | Path | None = None,
    store_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    client: ChatClient | None = None,
    created_at: str | None = None,
    write: bool = True,
) -> tuple[AdjudicationResult, Path | None]:
    """Adjudicate a Stage-2 result into the final diff.

    Args:
        original_doc_id / revision_doc_id: Stage-1 ids (locate the Stage-2 result
            and stamp the output).
        config: Stage-3 knobs (snapshotted into the result); defaults to
            ``Stage3Config()``.
        scoring_path: Explicit path to the Stage-2 ``ScoringResult`` JSON.  When
            ``None``, defaults to ``{store_dir}/{orig}__{rev}.scoring.json``.
        store_dir / out_dir: Default to ``config.store_dir`` / ``config.out_dir``.
        client: Optional explicit :class:`ChatClient`.  When ``None`` it is built
            from ``config`` lazily — and only if there is a package to adjudicate,
            so a fully-certain Stage-2 result needs no server.
        created_at: ISO-8601 timestamp; defaults to "now".  Injectable for tests.
        write: When True (default) the result is written and its path returned.

    Returns:
        ``(result, path)`` — the :class:`AdjudicationResult` and where it was
        written (``None`` when ``write`` is False).
    """
    if config is None:
        config = Stage3Config()
    store_dir = Path(store_dir if store_dir is not None else config.store_dir)
    out_dir = Path(out_dir if out_dir is not None else config.out_dir)

    if scoring_path is None:
        scoring_path = store_dir / scoring_filename(original_doc_id, revision_doc_id)
    scoring = read_scoring_result(scoring_path)

    # Build the client lazily, only when there is actually something to adjudicate.
    if client is None and (scoring.verify_packages or scoring.select_packages):
        client = ChatClient(config)

    if client is None:
        changes, verdicts = [], []  # nothing deferred; Stage-2 finals stand alone
    else:
        changes, verdicts = adjudicate_packages(scoring, client, config)

    result = build_result(scoring, changes, verdicts, config, created_at=created_at)

    path: Path | None = None
    if write:
        path = write_result(result, out_dir)
    return result, path


def main() -> None:
    """CLI entry point (``python -m stage3_adjudication.pipeline`` / ``pdf-diff-adjudicate``)."""
    import argparse
    import sys

    from stage2_scoring.config import ApiClientConfig

    _DEFAULTS = Stage3Config()

    parser = argparse.ArgumentParser(
        prog="python -m stage3_adjudication.pipeline",
        description="Adjudicate a Stage-2 scoring result with the LLM (Stage 3).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("original", metavar="ORIGINAL_DOC_ID",
                        help="Stage-1 doc id of the original document.")
    parser.add_argument("revision", metavar="REVISION_DOC_ID",
                        help="Stage-1 doc id of the revision document.")
    parser.add_argument("--scoring", metavar="PATH", default=None,
                        help="Path to the Stage-2 ScoringResult JSON "
                             "(default: STORE/ORIG__REV.scoring.json).")
    parser.add_argument("--store", metavar="DIR", default=_DEFAULTS.store_dir,
                        help="Directory the Stage-2 result lives in.")
    parser.add_argument("--out", metavar="DIR", default=_DEFAULTS.out_dir,
                        help="Directory to write the AdjudicationResult into.")
    parser.add_argument("--api-base-url", default=_DEFAULTS.api.api_base_url,
                        metavar="URL", help="OpenAI-compatible chat API base URL.")
    parser.add_argument("--api-key", action="store_true",
                        help="Require an API key (default: keyless local server).")
    parser.add_argument("--llm-model", default=_DEFAULTS.llm_model, metavar="NAME",
                        help="Chat model id (ignored by a single-model llama.cpp).")
    parser.add_argument("--temperature", type=float, default=_DEFAULTS.temperature,
                        metavar="T", help="Sampling temperature (0 = deterministic).")
    parser.add_argument("--max-tokens", type=int, default=_DEFAULTS.max_tokens,
                        metavar="N", help="Max tokens per verdict.")
    parser.add_argument("--no-cache", action="store_true",
                        help="Disable the on-disk verdict cache (always call the LLM).")
    parser.add_argument("--cache-dir", default=_DEFAULTS.verdict_cache_dir,
                        metavar="DIR", help="Verdict cache directory.")

    args = parser.parse_args()
    cfg = Stage3Config(
        api=ApiClientConfig(
            api_base_url=args.api_base_url,
            require_api_key=args.api_key,
            # Keep the stage default (120s): a local 12B model can take tens of
            # seconds per call; ApiClientConfig's own 30s default is embedder-sized.
            request_timeout=_DEFAULTS.api.request_timeout,
            max_retries=_DEFAULTS.api.max_retries,
        ),
        llm_model=args.llm_model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        verdict_cache_dir=None if args.no_cache else args.cache_dir,
        store_dir=args.store,
        out_dir=args.out,
    )
    res, out_path = adjudicate(
        args.original, args.revision, config=cfg, scoring_path=args.scoring,
    )
    s = res.stats
    print(
        f"Adjudicated {args.original} vs {args.revision}: "
        f"unchanged={s['unchanged']} changed={s['changed']} "
        f"added={s['added']} removed={s['removed']} "
        f"(packages={s['packages_adjudicated']}, "
        f"cache_hits={s['verdicts_from_cache']}) → {out_path}",
        file=sys.stdout,
    )


if __name__ == "__main__":
    main()
