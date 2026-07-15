"""Embedding of residual chunks — the only place Stage 2 produces vectors.

Per design decision #3:

* Only *residual* chunks (those left after exact hash matching) are embedded;
  the full document is never embedded.
* The embedder sits behind a small, swappable :class:`Embedder` protocol.
* The default implementation, :class:`ApiEmbedder`, calls a remote
  OpenAI-compatible ``/embeddings`` endpoint using the same credentials Stage 3
  uses for the LLM (read from the env var named in :class:`ApiClientConfig`).
* Embedding must be **deterministic**.

The embedding **dimension is never hardcoded**: it is taken from whatever the API
returns.  ``embed_residuals`` adds a disk cache keyed by Stage-1 ``content_hash``,
so text embedded in a previous run (or for a different document pair) is loaded
from disk instead of re-requested.

The suite exercises this module against a **live** OpenAI-compatible embedding
server through :class:`ApiEmbedder` (there is no hash-based stand-in); the HTTP
transport itself is mocked only where the request/batching/retry behaviour is
what is under test.

All embedders return a ``float32`` ndarray of shape ``(n_texts, dim)`` whose rows
are aligned 1:1 with the input order.  ``embed_residuals`` wraps this for a list
of chunks, embedding ``chunk.text`` in the given order.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np

from stage1_ingestion.models import Chunk
from stage2_scoring.config import ScoringConfig


@runtime_checkable
class Embedder(Protocol):
    """Minimal contract every embedder must satisfy.

    Implementations must be deterministic: the same ``texts`` must always yield
    the same array (down to the bits, where feasible).
    """

    @property
    def dim(self) -> int:
        """Dimensionality of the produced vectors."""
        ...

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return a ``(len(texts), dim)`` float32 array, row-aligned to ``texts``."""
        ...


def _validate_prompt(prompt: str | None) -> str | None:
    """Return ``prompt`` if it is a usable template, else raise.

    A prompt template must contain the ``{text}`` placeholder; without it the
    chunk text would be silently dropped from every request.
    """
    if prompt is None:
        return None
    if "{text}" not in prompt:
        raise EmbeddingApiError(
            f"embedding_prompt must contain the '{{text}}' placeholder; got {prompt!r}"
        )
    return prompt


def _apply_prompt(texts: list[str], prompt: str | None) -> list[str]:
    """Wrap each text in the prompt template (no-op when ``prompt`` is None)."""
    if not prompt:
        return texts
    return [prompt.format(text=t) for t in texts]


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize each row; rows with zero norm are left as zeros.

    Keeping the array float32 throughout avoids dtype drift that could make
    cosine scores environment-dependent.
    """
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    # Avoid division by zero for empty/degenerate text.
    safe = np.where(norms == 0.0, 1.0, norms)
    return (matrix / safe).astype(np.float32)


# ---------------------------------------------------------------------------
# Remote API embedder
# ---------------------------------------------------------------------------

class EmbeddingApiError(RuntimeError):
    """A non-retryable failure from the embeddings API (e.g. 400/401/404)."""


class TransientApiError(EmbeddingApiError):
    """A retryable failure (network error, timeout, 429, or 5xx)."""


@runtime_checkable
class HttpClient(Protocol):
    """Minimal HTTP transport so :class:`ApiEmbedder` can be mocked in tests."""

    def post_json(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout: float,
    ) -> dict[str, Any]:
        """POST ``payload`` as JSON and return the parsed JSON response.

        Implementations must raise :class:`TransientApiError` for retryable
        failures and :class:`EmbeddingApiError` for permanent ones.
        """
        ...


class _UrllibHttpClient:
    """Default :class:`HttpClient` backed by the stdlib ``urllib`` (no new deps)."""

    def post_json(self, url, headers, payload, timeout):  # type: ignore[no-untyped-def]
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={**headers, "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read()
        except urllib.error.HTTPError as e:  # server responded with an error code
            if e.code == 429 or 500 <= e.code < 600:
                raise TransientApiError(f"HTTP {e.code} from embeddings API") from e
            raise EmbeddingApiError(f"HTTP {e.code} from embeddings API") from e
        except (urllib.error.URLError, TimeoutError) as e:  # network / timeout
            raise TransientApiError(f"network error calling embeddings API: {e}") from e
        return json.loads(body)


class ApiEmbedder:
    """Default embedder: a remote OpenAI-compatible ``/embeddings`` endpoint.

    Uses ``config.api`` for the endpoint and credentials (the API key is read
    from the environment variable *named* by ``config.api.api_key_env_var`` — the
    key is never stored on the instance's config or in any snapshot) and
    ``config.embedding_model`` for the model.  Requests are batched per
    ``config.embedding_batch_size`` and retried with exponential backoff on
    transient errors.

    The embedding dimension is discovered from the first API response (never
    hardcoded) and exposed via :attr:`dim` once known.
    """

    def __init__(
        self,
        config: ScoringConfig,
        *,
        client: HttpClient | None = None,
        sleep: Callable[[float], None] = time.sleep,
        normalize: bool = True,
        backoff_base: float = 0.5,
    ) -> None:
        import os

        api = config.api
        self._url = api.api_base_url.rstrip("/") + "/embeddings"
        self._model = config.embedding_model
        self._batch_size = max(1, config.embedding_batch_size)
        self._timeout = api.request_timeout
        self._max_retries = api.max_retries
        self._client = client if client is not None else _UrllibHttpClient()
        self._sleep = sleep
        self._normalize = normalize
        self._backoff_base = backoff_base
        self._prompt = _validate_prompt(config.embedding_prompt)
        self._dim: int | None = None  # discovered from the API, not configured

        key = os.environ.get(api.api_key_env_var)
        if key:
            self._headers = {"Authorization": f"Bearer {key}"}
        elif api.require_api_key:
            raise EmbeddingApiError(
                f"API key env var {api.api_key_env_var!r} is not set; "
                "cannot call the embeddings endpoint (set api.require_api_key="
                "False for a keyless local server such as Ollama)"
            )
        else:
            # Keyless local OpenAI-compatible server (Ollama, LM Studio, ...).
            self._headers = {}

    @property
    def dim(self) -> int:
        # 0 until the first successful response reveals the model's dimension.
        return self._dim or 0

    def _request_with_retry(self, batch: list[str]) -> dict[str, Any]:
        """POST one batch, retrying transient errors with exponential backoff."""
        payload = {"model": self._model, "input": batch}
        delay = self._backoff_base
        last: TransientApiError | None = None
        for attempt in range(self._max_retries + 1):
            try:
                return self._client.post_json(
                    self._url, self._headers, payload, self._timeout
                )
            except TransientApiError as e:
                last = e
                if attempt >= self._max_retries:
                    break
                self._sleep(delay)
                delay *= 2
        assert last is not None
        raise last

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim or 0), dtype=np.float32)
        prepared = _apply_prompt(texts, self._prompt)
        rows: list[np.ndarray] = []
        for start in range(0, len(prepared), self._batch_size):
            batch = prepared[start : start + self._batch_size]
            resp = self._request_with_retry(batch)
            # Sort by the API's per-item ``index`` to guarantee row alignment to
            # the batch input order, even if the API returns items out of order.
            items = sorted(resp["data"], key=lambda d: d["index"])
            vecs = np.asarray([it["embedding"] for it in items], dtype=np.float32)
            if self._dim is None:
                self._dim = vecs.shape[1]
            rows.append(vecs)
        matrix = np.vstack(rows).astype(np.float32)
        return _l2_normalize(matrix) if self._normalize else matrix


class SentenceTransformerEmbedder:
    """In-process embedder backed by a local ``sentence-transformers`` model.

    Use this to run an embedding model on the same machine with no server
    (``embedder_backend == "local"``).  The model is loaded lazily on first use
    — so merely constructing the embedder, e.g. for backend dispatch, neither
    imports torch nor downloads weights — or injected directly (tests do this).

    Embeddings are deterministic (the model runs in eval mode with no sampling)
    and L2-normalized, matching the rest of the stage.  The dimension is taken
    from the model, never hardcoded.
    """

    def __init__(
        self,
        model_name: str,
        *,
        model: Any | None = None,
        device: str | None = None,
        normalize: bool = True,
        batch_size: int = 64,
        prompt_name: str | None = None,
        prompt: str | None = None,
    ) -> None:
        self._model_name = model_name
        self._model = model
        self._device = device
        self._normalize = normalize
        self._batch_size = max(1, batch_size)
        self._prompt_name = prompt_name
        self._prompt = _validate_prompt(prompt)
        self._dim: int | None = (
            int(model.get_sentence_embedding_dimension()) if model is not None else None
        )

    def _ensure_model(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:  # pragma: no cover - exercised only without the extra
                raise EmbeddingApiError(
                    "embedder_backend='local' requires sentence-transformers; "
                    'install it with `pip install "pdf-diff-tool[local]"` '
                    "(or `pip install sentence-transformers`)."
                ) from e
            self._model = SentenceTransformer(self._model_name, device=self._device)
            self._dim = int(self._model.get_sentence_embedding_dimension())
        return self._model

    @property
    def dim(self) -> int:
        # 0 until the model is loaded (lazy), then the model's true dimension.
        return self._dim or 0

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim or 0), dtype=np.float32)
        model = self._ensure_model()
        kwargs: dict[str, Any] = {
            "batch_size": self._batch_size,
            "convert_to_numpy": True,
            "normalize_embeddings": self._normalize,
            "show_progress_bar": False,
        }
        if self._prompt_name is not None:
            kwargs["prompt_name"] = self._prompt_name
        vecs = model.encode(_apply_prompt(list(texts), self._prompt), **kwargs)
        return np.asarray(vecs, dtype=np.float32)


def make_default_embedder(config: ScoringConfig) -> Embedder:
    """Construct the embedder selected by ``config.embedder_backend``.

    * ``"api"`` (default) -> :class:`ApiEmbedder` (remote or local OpenAI-compatible
      ``/embeddings`` endpoint).
    * ``"local"`` -> :class:`SentenceTransformerEmbedder` (in-process, no server).
    """
    backend = (config.embedder_backend or "api").lower()
    if backend == "api":
        return ApiEmbedder(config)
    if backend in ("local", "sentence-transformers", "st"):
        return SentenceTransformerEmbedder(
            config.embedding_model,
            device=config.embedding_device,
            batch_size=config.embedding_batch_size,
            prompt=config.embedding_prompt,
        )
    raise EmbeddingApiError(
        f"unknown embedder_backend {config.embedder_backend!r}; "
        "expected 'api' or 'local'"
    )


# ---------------------------------------------------------------------------
# Disk cache, keyed by Stage-1 content_hash
# ---------------------------------------------------------------------------

def _sanitize(name: str) -> str:
    """Make a model id safe to use as a directory name."""
    return "".join(c if c.isalnum() or c in "-._" else "_" for c in name)


def _cache_namespace(config: ScoringConfig) -> str:
    """Cache namespace for a config: the model id, plus a prompt fingerprint.

    The embedding of a chunk depends on both the model and the prompt template
    wrapped around it, so the prompt must be part of the cache key — otherwise
    switching prompts would wrongly reuse vectors embedded under a different one.
    A no-prompt run keeps the bare model namespace (back-compat with old caches).
    """
    if not config.embedding_prompt:
        return config.embedding_model
    digest = hashlib.sha256(config.embedding_prompt.encode("utf-8")).hexdigest()[:12]
    return f"{config.embedding_model}__p{digest}"


class EmbeddingCache:
    """A tiny on-disk vector cache keyed by ``(embedding_model, content_hash)``.

    Vectors are stored as ``.npy`` files under ``{cache_dir}/{model}/``.  Keying
    on the Stage-1 content hash means identical text is never re-embedded across
    runs or document pairs; namespacing by model keeps vectors from different
    embedding models from colliding.  Chunks with an empty ``content_hash`` are
    never cached (an empty key would collide across all unhashed chunks).
    """

    def __init__(self, cache_dir: str | Path, model: str) -> None:
        self._dir = Path(cache_dir) / _sanitize(model)

    def get(self, content_hash: str) -> np.ndarray | None:
        if not content_hash:
            return None
        path = self._dir / f"{content_hash}.npy"
        if not path.exists():
            return None
        try:
            return np.load(path).astype(np.float32)
        except (OSError, ValueError):
            # A corrupt/partial cache file is treated as a miss, not a failure.
            return None

    def put(self, content_hash: str, vector: np.ndarray) -> None:
        if not content_hash:
            return
        self._dir.mkdir(parents=True, exist_ok=True)
        path = self._dir / f"{content_hash}.npy"
        # Write to a temp file then rename, so a concurrent reader never sees a
        # half-written vector (cache must be safe across runs).
        tmp = self._dir / f"{content_hash}.{id(vector)}.tmp.npy"
        np.save(tmp, vector.astype(np.float32))
        tmp.replace(path)


def embed_residuals(
    chunks: list[Chunk],
    config: ScoringConfig,
    embedder: Embedder | None = None,
) -> np.ndarray:
    """Embed residual chunks' text, returning vectors aligned to ``chunks`` order.

    The on-disk cache (``config.embedding_cache_dir``) is consulted first; only
    cache **misses** are sent to the embedder, and freshly embedded vectors are
    written back.  This makes the API embedder cheap on re-runs and lets cache
    hits cross document pairs (the key is the Stage-1 ``content_hash``).

    Args:
        chunks: Residual chunks (post hash-match) to embed.
        config: Scoring config (selects the default embedder and cache dir).
        embedder: Optional explicit embedder; when ``None`` the configured
            :class:`ApiEmbedder` is built lazily.  Tests pass an
            :class:`ApiEmbedder` bound to the live embedding server here.

    Returns:
        A ``(len(chunks), dim)`` float32 ndarray; row ``i`` is the embedding of
        ``chunks[i].text``.  An empty input yields a ``(0, dim)`` array.
    """
    texts = [c.text for c in chunks]

    # Nothing to embed: return the correctly-shaped empty matrix WITHOUT building
    # an embedder — a fully-hash-matched pair of documents must never require an
    # embedding backend (or its API key) at all.
    if not chunks:
        dim = embedder.dim if embedder is not None else 0
        return np.zeros((0, dim), dtype=np.float32)

    # Straight pass-through when there is no cache to consult (tests that disable
    # the disk cache).
    if not config.embedding_cache_dir:
        if embedder is None:
            embedder = make_default_embedder(config)
        return embedder.embed(texts)

    cache = EmbeddingCache(config.embedding_cache_dir, _cache_namespace(config))

    # 1. Load whatever is already cached; collect the misses.
    cached: list[np.ndarray | None] = [cache.get(c.content_hash) for c in chunks]
    miss_positions = [i for i, v in enumerate(cached) if v is None]

    # 2. Embed only the misses (and only build the embedder if there are any).
    if miss_positions:
        if embedder is None:
            embedder = make_default_embedder(config)
        miss_vectors = embedder.embed([texts[i] for i in miss_positions])
        for k, i in enumerate(miss_positions):
            vec = np.asarray(miss_vectors[k], dtype=np.float32)
            cached[i] = vec
            cache.put(chunks[i].content_hash, vec)

    # 3. Assemble in chunk order.
    return np.vstack([v for v in cached]).astype(np.float32)
