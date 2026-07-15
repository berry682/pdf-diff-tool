"""Tunable configuration for Stage 4 (the review UI / web app).

A single :class:`Stage4Config` dataclass carries the web-server bind address, the
per-run working directory, and the two upstream model endpoints Stage 4 needs to
drive Stages 1-3.  It mirrors the plain-dataclass, defaulted-field style of
:class:`stage2_scoring.config.ScoringConfig` / :class:`stage3_adjudication.config.Stage3Config`.

Stage 4 does not embed or adjudicate itself — it *orchestrates* the earlier
stages — so it re-uses their config blocks rather than re-declaring thresholds.
The defaults target the same **local, keyless** llama.cpp servers the other
stages default to (embedder on :8080, adjudicator on :8001).

SECURITY: no secret is stored here (the upstream configs read any API key from
the environment at call time; Stage 4 never serializes one).
"""

from __future__ import annotations

from dataclasses import dataclass

# Version stamped into rendered reports; bump when the view schema changes.
STAGE4_VERSION = "0.1.0"

# Stage identifier, for parity with the other stages' manifests.
STAGE_NAME = "review"

# The EmbeddingGemma document prompt Stage 2 was calibrated with (see
# stage2_scoring.config).  Sent verbatim so a UI-driven run matches the CLI's numbers.
EMBEDDINGGEMMA_PROMPT = "title: none | text: {text}"


@dataclass
class Stage4Config:
    """All knobs for one Stage-4 web session."""

    # --- Web server --------------------------------------------------------
    # Bind address.  Defaults to loopback: this is a single-user local review
    # tool driving local models, never meant to face a network.
    host: str = "127.0.0.1"
    port: int = 8000

    # --- Working storage ---------------------------------------------------
    # Root under which each comparison gets its own run directory (uploaded
    # PDFs + the three stages' intermediate stores + the final diff.json).
    work_dir: str = "output/stage4_runs"

    # --- Upstream model endpoints (drive Stages 2 & 3) ---------------------
    # Stage-2 embedder (EmbeddingGemma) — OpenAI-compatible /embeddings.
    embed_base_url: str = "http://127.0.0.1:8080/v1"
    embed_model: str = "ggml-org/embeddinggemma-300M-GGUF"
    # Stage-3 adjudicator (Gemma) — OpenAI-compatible /chat/completions.
    llm_base_url: str = "http://127.0.0.1:8001/v1"

    # --- Upload guard ------------------------------------------------------
    # Reject an upload larger than this many bytes (a defensive cap; the sample
    # specs are tens of KB, real ones a few MB).
    max_upload_bytes: int = 64 * 1024 * 1024
