"""Shared fixtures for the scoring test suite — wired to the **live** embedder.

By project decision the scoring tests no longer use a hash-based stand-in: every
test that needs vectors talks to a real OpenAI-compatible embedding server
(EmbeddingGemma-300M served by llama.cpp).  These fixtures build a
:class:`~stage2_scoring.embed.ApiEmbedder` pointed at that server and skip — with an
actionable reason — when it is unreachable, so a missing server fails loudly
rather than silently passing.

Start the server with::

    llama-server -hf ggml-org/embeddinggemma-300M-GGUF --embeddings \\
        --ctx-size 2048 --ubatch-size 2048 --port 8080

The ``--ubatch-size`` must be >= the longest chunk's token count (EmbeddingGemma
uses mean pooling, so a whole sequence must fit one physical batch); 2048 is safe.
"""

from __future__ import annotations

import urllib.error
import urllib.request

import pytest

from stage2_scoring.config import ApiClientConfig, ScoringConfig
from stage2_scoring.embed import ApiEmbedder

# --- Live server coordinates (the local llama.cpp EmbeddingGemma endpoint) -----
LIVE_BASE_URL = "http://127.0.0.1:8080/v1"
LIVE_MODEL = "ggml-org/embeddinggemma-300M-GGUF"
# EmbeddingGemma is trained with a task prefix; its document encoding expects
# this template (mirrors the production `--embeddinggemma` flag).
LIVE_PROMPT = "title: none | text: {text}"


def make_live_config(**overrides) -> ScoringConfig:
    """Return a :class:`ScoringConfig` bound to the live embedding server.

    Caching is disabled by default so every test genuinely round-trips through
    the server; ``require_api_key`` is False because the local server is keyless.
    Any field can be overridden (tests pass calibrated thresholds this way).
    """
    base = dict(
        embedder_backend="api",
        embedding_model=LIVE_MODEL,
        embedding_prompt=LIVE_PROMPT,
        embedding_cache_dir=None,
        api=ApiClientConfig(api_base_url=LIVE_BASE_URL, require_api_key=False),
    )
    base.update(overrides)
    return ScoringConfig(**base)


def _server_reachable(timeout: float = 3.0) -> bool:
    """True if the live embedding server answers ``GET /v1/models``."""
    try:
        with urllib.request.urlopen(
            LIVE_BASE_URL.rstrip("/") + "/models", timeout=timeout
        ) as resp:
            return 200 <= resp.status < 300
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


@pytest.fixture(scope="session")
def live_server() -> str:
    """Session guard: skip the whole live-embedder set if the server is down."""
    if not _server_reachable():
        pytest.skip(
            f"live embedding server not reachable at {LIVE_BASE_URL}; start it with: "
            f"llama-server -hf {LIVE_MODEL} --embeddings --ctx-size 2048 "
            f"--ubatch-size 2048 --port 8080"
        )
    return LIVE_BASE_URL


@pytest.fixture
def live_config(live_server):
    """The :func:`make_live_config` factory (gated on a reachable server)."""
    return make_live_config


@pytest.fixture
def live_embedder(live_server) -> ApiEmbedder:
    """An :class:`ApiEmbedder` bound to the live server (gated on reachability)."""
    return ApiEmbedder(make_live_config())
