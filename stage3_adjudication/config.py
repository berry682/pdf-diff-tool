"""Tunable configuration for Stage 3 (LLM adjudication).

A single :class:`Stage3Config` dataclass carries the LLM endpoint, decoding knobs,
prompt-template version, and I/O paths — mirroring :class:`stage2_scoring.config.ScoringConfig`
(plain dataclass, defaulted fields, snapshotted into the result manifest via
``dataclasses.asdict``).

The endpoint/credential block is the SAME :class:`stage2_scoring.config.ApiClientConfig`
Stage 2 uses for embeddings — deliberately shared so both stages point at the same
kind of OpenAI-compatible server.  The defaults here target a **local, keyless**
llama.cpp server (the Gemma adjudicator); override ``api`` for a remote keyed API.

SECURITY: no secret is stored.  ``api.api_key_env_var`` is the *name* of the env var
holding the key; the key is read from the environment at call time and never
serialized into the result snapshot.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from stage2_scoring.config import ApiClientConfig

# Version stamped into every AdjudicationResult; bump when the on-disk schema changes.
STAGE3_VERSION = "0.1.0"

# Stage identifier written into the result manifest's ``stage`` field.
STAGE_NAME = "adjudication"


def _default_local_api() -> ApiClientConfig:
    """A keyless local OpenAI-compatible endpoint (the served Gemma).

    Points at llama.cpp's default OpenAI-compatible route; ``require_api_key`` is
    False because the local server needs no auth.  Swap for a remote keyed API by
    passing an ``ApiClientConfig`` with ``require_api_key=True`` and the base URL.
    """
    return ApiClientConfig(
        api_base_url="http://127.0.0.1:8001/v1",
        require_api_key=False,
        # A local 12B model can take tens of seconds per call (long prompts, load,
        # a cold cache); the embedder's 30s default is too tight here.  This is a
        # PER-ATTEMPT timeout and the client still retries transient timeouts.
        request_timeout=120.0,
    )


@dataclass
class Stage3Config:
    """All knobs for one adjudication run."""

    # --- LLM endpoint / credentials (shared block with Stage 2) ------------
    api: ApiClientConfig = field(default_factory=_default_local_api)
    # Chat model id requested from the API.  A single-model llama.cpp server
    # ignores this field, but it is sent for OpenAI-compatibility and recorded
    # in the snapshot for provenance.
    llm_model: str = "local-gemma"

    # --- Decoding ----------------------------------------------------------
    # Temperature 0 for near-determinism: adjudication is a classification, not a
    # creative task.  (The server's own default temperature is overridden here.)
    temperature: float = 0.0
    # Verdicts are small (a boolean or an index plus a short reason).  1024 gives
    # generous headroom: a reply truncated at the token cap is invalid JSON and
    # would abort the package (LLMResponseError is non-retryable), so we keep a
    # wide margin over the "one short sentence" the prompt asks for.
    max_tokens: int = 1024

    # --- Prompts -----------------------------------------------------------
    # Version tag for the prompt templates.  Folded into BOTH the config snapshot
    # and the verdict-cache key, so changing a prompt never reuses a stale verdict.
    prompt_version: str = "v1"

    # --- Verdict cache -----------------------------------------------------
    # Directory for the on-disk verdict cache, keyed by (package signature, model,
    # prompt version).  Keeps re-runs cheap and stable despite the LLM not being
    # bit-deterministic.  Set to ``None`` to disable (tests that must always call).
    verdict_cache_dir: str | None = "output/verdict_cache"

    # --- I/O paths ---------------------------------------------------------
    # Directory the Stage-2 ScoringResult lives in (and, by default, where the
    # AdjudicationResult is written).  Packages are self-contained, so no Stage-1
    # store lookup is needed.
    store_dir: str = "output"
    out_dir: str = "output"
