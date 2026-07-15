"""Tunable configuration for Stage 2 (scoring).

A single :class:`ScoringConfig` dataclass carries every threshold and path the
stage needs, mirroring the :class:`stage1_ingestion.models.PipelineConfig` style: plain
dataclass, defaulted fields, serialized into the result manifest via
``dataclasses.asdict``.

CALIBRATION — the gating thresholds below were calibrated (2026-06-18) against
the ``test_samples`` fixture (Aurora spec v2.3 -> v2.4, ground truth in
``test_samples/changes.md``) using EmbeddingGemma-300M with its document prompt
(``--embeddinggemma``).  ``floor`` is embedder-specific (the cosine distribution
is model-dependent); re-check it if you swap embedding models.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Version stamped into every ScoringResult, mirroring ingestion's
# ``PIPELINE_VERSION``.  Bump when the on-disk result schema changes.
SCORING_VERSION = "0.1.0"

# Stage identifier written into the result manifest's ``stage`` field.
STAGE_NAME = "scoring"


@dataclass
class ApiClientConfig:
    """Shared settings for the remote OpenAI-compatible API.

    This block is deliberately separated so **Stage 3** (the LLM stage) can reuse
    exactly the same endpoint/credential configuration that Stage 2 uses for
    embeddings.

    SECURITY: this holds **no secret**.  ``api_key_env_var`` is the *name* of the
    environment variable that contains the key; the key itself is read from the
    process environment at call time and is therefore never serialized into the
    ScoringResult config snapshot.
    """

    # Base URL of the OpenAI-compatible API (no trailing ``/embeddings``; the
    # embedder appends the route).  Override for Azure/self-hosted gateways.
    api_base_url: str = "https://api.openai.com/v1"
    # NAME of the env var holding the API key — never the key itself.
    api_key_env_var: str = "LLM_API_KEY"
    # Per-request HTTP timeout, in seconds.
    request_timeout: float = 30.0
    # Maximum retries on transient failures (network errors, 429, 5xx); the
    # embedder backs off exponentially between attempts.
    max_retries: int = 3
    # When True (default), a missing API key raises — the behaviour expected of
    # the remote OpenAI endpoint.  Set False for a *local* OpenAI-compatible
    # server (Ollama, LM Studio, vLLM, text-embeddings-inference, ...) that
    # needs no auth: the embedder then sends no Authorization header.
    require_api_key: bool = True


@dataclass
class ScoringConfig:
    """All knobs for one scoring run.

    Grouped by concern: similarity gating, the deferred boundary guard, the
    embedder, and I/O paths.
    """

    # --- Similarity gating -------------------------------------------------
    # Cosine floor for *existence* of a cross-side match.  A residual chunk
    # with no neighbour at or above this floor is an orphan (added/removed).
    # This is a floor, NOT a rank: top_k only sizes candidate lists.
    # CALIBRATED: every genuine cross-side match on the fixture scored >= 0.69
    # (lowest was a partial heading-merge at 0.687); the spurious match a pure
    # addition drew from a shared verbatim boilerplate paragraph scored 0.63.
    # 0.60 keeps all genuine matches with margin and lets that ambiguous addition
    # defer to Stage 3 as a "select" package rather than risk a false orphan —
    # raising the floor enough to orphan it (>0.63) would sit only ~0.06 below a
    # genuine partial, too fragile to justify on a single fixture.
    floor: float = 0.60

    # Number of cross-side neighbours kept per row and per column when building
    # candidate lists.  Sizes "select" packages; never decides existence.
    # CALIBRATED: largest candidate set observed was 4; 5 covers it with headroom.
    top_k: int = 5

    # --- Boundary guard (deferred to v2; counted only) ---------------------
    # On candidate pairs we compute a cheap length ratio and a substring
    # containment flag, COUNT how many trip the guard, and store flagged pair
    # ids.  Nothing else is done with them in v1.
    #
    # A pair is length-suspect when min(len)/max(len) < this ratio.
    boundary_length_ratio: float = 0.5  # PLACEHOLDER — calibrate in final step
    # Containment is only considered for texts at least this many characters
    # long, to avoid trivially-contained short strings.
    boundary_containment_min_chars: int = 16  # PLACEHOLDER — calibrate in final step

    # --- Embedder ----------------------------------------------------------
    # Which embedder ``make_default_embedder`` builds:
    #   "api"   -> ApiEmbedder: a remote OR local OpenAI-compatible /embeddings
    #              endpoint (OpenAI, Ollama, LM Studio, vLLM, text-embeddings-
    #              inference, ...).  Configured via ``api`` + ``embedding_model``;
    #              for a keyless local server set ``api.require_api_key = False``.
    #   "local" -> SentenceTransformerEmbedder: an in-process sentence-transformers
    #              model, no server.  ``embedding_model`` is the HF/ST model id.
    embedder_backend: str = "api"
    # Torch device for the in-process "local" backend ("cpu", "cuda", "mps", or
    # None to let sentence-transformers auto-select).  Ignored by other backends.
    embedding_device: str | None = None

    # Residual embeddings come from a remote OpenAI-compatible /embeddings
    # endpoint.  Shared credential/endpoint settings live in ``api`` so Stage 3
    # can reuse them; the fields below are embedding-specific.
    api: ApiClientConfig = field(default_factory=ApiClientConfig)
    # Embedding model id requested from the API (e.g. an OpenAI embeddings model),
    # or the sentence-transformers model id when ``embedder_backend == "local"``.
    embedding_model: str = "text-embedding-3-small"
    # Texts per /embeddings request; tune to the provider's batch limits.
    embedding_batch_size: int = 64
    # Optional prompt template wrapped around every text before embedding. Must
    # contain the ``{text}`` placeholder. Some models are trained with task
    # prefixes and degrade without them — notably EmbeddingGemma, whose document
    # encoding expects ``"title: none | text: {text}"``. ``None`` (default) sends
    # the raw text unchanged. The template is part of the cache key, so switching
    # prompts never reuses vectors embedded under a different one.
    embedding_prompt: str | None = None
    # Directory for the on-disk embedding cache, keyed by Stage-1 content_hash so
    # already-embedded text is never re-requested across runs or document pairs.
    # Set to ``None`` to disable caching (e.g. tests that must always hit the
    # live embedding server).
    # NOTE: the embedding *dimension* is never configured here — it is taken from
    # whatever the API returns.
    embedding_cache_dir: str | None = "output/embeddings_cache"

    # --- I/O paths ---------------------------------------------------------
    # Directory the two input documents were written to by Stage 1
    # (consumed via ``stage1_ingestion.store.load_document``).
    store_dir: str = "output"
    # Directory the single ScoringResult JSON is written to.
    out_dir: str = "output"
