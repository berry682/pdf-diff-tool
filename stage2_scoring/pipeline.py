"""End-to-end Stage-2 (scoring) pipeline.

Wires the stage's modules in order and persists the single result, mirroring the
structure of :mod:`stage1_ingestion.pipeline`:

1. :func:`stage1_ingestion.store.load_document` — load both Stage-1 chunk stores.
2. :func:`stage2_scoring.hash_match.match_by_hash` — exact, instance-aware hash match;
   yields the ``unchanged`` pairs and the per-side residuals.
3. :func:`stage2_scoring.embed.embed_residuals` — embed **only** the residuals (never the
   full document), behind the swappable :class:`~stage2_scoring.embed.Embedder`.
4. :func:`stage2_scoring.similarity.compute_similarity` — exact brute-force cosine with
   bidirectional top-k.
5. :func:`stage2_scoring.pairing.pair_residuals` — floor gating, mutual-best, orphan
   classification, package building, boundary counting.
6. :func:`stage2_scoring.route.build_result` / :func:`stage2_scoring.route.write_result` —
   assemble and persist the one :class:`~stage2_scoring.types.ScoringResult`.

The only public entry-point is :func:`score`; a thin CLI is available via
``python -m stage2_scoring.pipeline``.  Stage 2 calls no LLM (decision #8).
"""

from __future__ import annotations

from pathlib import Path

from stage1_ingestion.store import load_document
from stage2_scoring.config import ApiClientConfig, ScoringConfig
from stage2_scoring.embed import Embedder, embed_residuals, make_default_embedder
from stage2_scoring.hash_match import match_by_hash
from stage2_scoring.pairing import pair_residuals
from stage2_scoring.route import build_result, write_result
from stage2_scoring.similarity import compute_similarity
from stage2_scoring.types import ScoringResult


def score(
    original_doc_id: str,
    revision_doc_id: str,
    *,
    config: ScoringConfig | None = None,
    store_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    embedder: Embedder | None = None,
    created_at: str | None = None,
    write: bool = True,
) -> tuple[ScoringResult, Path | None]:
    """Run the full scoring stage over two already-ingested documents.

    Args:
        original_doc_id: Stage-1 id of the document labeled "original".
        revision_doc_id: Stage-1 id of the document labeled "revision".
        config: Scoring thresholds (snapshotted into the result); defaults to
            ``ScoringConfig()``.
        store_dir: Directory the Stage-1 stores live in.  Defaults to
            ``config.store_dir``.
        out_dir: Directory to write the result into.  Defaults to
            ``config.out_dir``.
        embedder: Optional explicit embedder.  When ``None`` the configured
            :class:`~stage2_scoring.embed.ApiEmbedder` is built lazily — and only if
            there is at least one residual to embed.  Tests pass an
            :class:`~stage2_scoring.embed.ApiEmbedder` bound to the live embedding
            server here.
        created_at: ISO-8601 timestamp for the result; defaults to "now".
            Injectable for deterministic tests.
        write: When True (default) the result is written to ``out_dir`` and its
            path returned; when False nothing is written and the path is ``None``.

    Returns:
        ``(result, path)`` — the assembled :class:`ScoringResult` and the path it
        was written to (``None`` when ``write`` is False).
    """
    if config is None:
        config = ScoringConfig()
    store_dir = Path(store_dir if store_dir is not None else config.store_dir)
    out_dir = Path(out_dir if out_dir is not None else config.out_dir)

    # 1. Load both Stage-1 chunk stores (we only need the chunks here).
    original_chunks, _ = load_document(store_dir, original_doc_id)
    revision_chunks, _ = load_document(store_dir, revision_doc_id)

    # 2. Exact hash match first (decision #2): unchanged pairs + residuals.
    unchanged, residual_original, residual_revision = match_by_hash(
        original_chunks, revision_chunks
    )

    # 3. Embed residuals only (decision #3).  Build the default embedder lazily,
    #    and only when there is actually something to embed, so the fully-matched
    #    case never triggers a model download.
    if embedder is None and (residual_original or residual_revision):
        embedder = make_default_embedder(config)
    original_emb = embed_residuals(residual_original, config, embedder)
    revision_emb = embed_residuals(residual_revision, config, embedder)

    # 4. Exact brute-force cosine + bidirectional top-k (decision #4).
    similarity = compute_similarity(original_emb, revision_emb, config.top_k)

    # 5. Floor gating, pairing, orphan classification, packaging (decisions #5-#7,#10).
    pairing = pair_residuals(residual_original, residual_revision, similarity, config)

    # 6. Assemble the single result and (optionally) persist it (decision #12).
    result = build_result(
        original_doc_id,
        revision_doc_id,
        unchanged,
        residual_original,
        residual_revision,
        pairing,
        config,
        created_at=created_at,
    )

    path: Path | None = None
    if write:
        path = write_result(result, out_dir)
    return result, path


def main() -> None:
    """CLI entry point (``python -m stage2_scoring.pipeline`` / ``pdf-diff-score``)."""
    import argparse
    import sys

    _DEFAULTS = ScoringConfig()

    parser = argparse.ArgumentParser(
        prog="python -m stage2_scoring.pipeline",
        description="Score two ingested documents (Stage 2).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("original", metavar="ORIGINAL_DOC_ID",
                        help="Stage-1 doc id of the original document.")
    parser.add_argument("revision", metavar="REVISION_DOC_ID",
                        help="Stage-1 doc id of the revision document.")
    parser.add_argument("--store", metavar="DIR", default=_DEFAULTS.store_dir,
                        help="Directory the Stage-1 chunk stores live in.")
    parser.add_argument("--out", metavar="DIR", default=_DEFAULTS.out_dir,
                        help="Directory to write the ScoringResult into.")
    # --- Optional threshold overrides (all default to the config placeholders) -
    parser.add_argument("--floor", type=float, default=_DEFAULTS.floor, metavar="F",
                        help="Cosine floor for match existence.")
    parser.add_argument("--top-k", type=int, default=_DEFAULTS.top_k, metavar="K",
                        help="Neighbours kept per row/column (sizes candidate lists).")
    parser.add_argument("--backend", default=_DEFAULTS.embedder_backend,
                        choices=["api", "local"],
                        help="Embedder backend: 'api' (remote/local OpenAI-compatible "
                             "server) or 'local' (in-process sentence-transformers).")
    parser.add_argument("--embedding-model", default=_DEFAULTS.embedding_model,
                        metavar="NAME", help="Embeddings model id (API model name, or "
                             "sentence-transformers/HF id when --backend local).")
    parser.add_argument("--embedding-batch-size", type=int,
                        default=_DEFAULTS.embedding_batch_size, metavar="N",
                        help="Texts per /embeddings request; lower it if a local "
                             "server rejects large batches.")
    parser.add_argument("--embedding-prompt", default=_DEFAULTS.embedding_prompt,
                        metavar="TPL", help="Prompt template wrapped around each "
                             "text before embedding; must contain '{text}'. Some "
                             "models need a task prefix.")
    parser.add_argument("--embeddinggemma", action="store_true",
                        help="Shortcut for the EmbeddingGemma document prompt "
                             "(--embedding-prompt 'title: none | text: {text}').")
    parser.add_argument("--api-base-url", default=_DEFAULTS.api.api_base_url,
                        metavar="URL", help="OpenAI-compatible API base URL "
                             "(e.g. http://localhost:11434/v1 for Ollama).")
    parser.add_argument("--no-api-key", action="store_true",
                        help="Don't require an API key (keyless local server "
                             "such as Ollama / LM Studio / vLLM).")
    parser.add_argument("--device", default=_DEFAULTS.embedding_device, metavar="DEV",
                        help="Torch device for --backend local (cpu/cuda/mps; "
                             "default: auto).")

    args = parser.parse_args()
    if args.embeddinggemma and args.embedding_prompt:
        parser.error("--embeddinggemma and --embedding-prompt are mutually exclusive")
    embedding_prompt = (
        "title: none | text: {text}" if args.embeddinggemma else args.embedding_prompt
    )
    cfg = ScoringConfig(
        floor=args.floor,
        top_k=args.top_k,
        embedder_backend=args.backend,
        embedding_model=args.embedding_model,
        embedding_batch_size=args.embedding_batch_size,
        embedding_prompt=embedding_prompt,
        embedding_device=args.device,
        api=ApiClientConfig(
            api_base_url=args.api_base_url,
            require_api_key=not args.no_api_key,
        ),
        store_dir=args.store,
        out_dir=args.out,
    )
    res, out_path = score(args.original, args.revision, config=cfg)
    s = res.stats
    print(
        "Scored "
        f"{args.original} vs {args.revision}: "
        f"unchanged={s['unchanged']} "
        f"added={s['added']} removed={s['removed']} "
        f"verify={s['verify']} select={s['select']} → {out_path}",
        file=sys.stdout,
    )


if __name__ == "__main__":
    main()
