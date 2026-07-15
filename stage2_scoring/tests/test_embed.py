"""Tests for stage2_scoring.embed.

* Embedder contract (determinism, row-alignment, shape/dtype) is checked against
  the **live** embedding server via the ``live_embedder`` fixture — the suite no
  longer ships a hash-based stand-in.
* ApiEmbedder's transport behaviour (batching, order alignment, retry/backoff,
  disk-cache short-circuit) is exercised against a *mocked* HTTP client, so those
  request-shape assertions stay fast and need no server.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from stage1_ingestion.models import Chunk
from stage2_scoring.config import ApiClientConfig, ScoringConfig
from stage2_scoring.embed import (
    ApiEmbedder,
    Embedder,
    EmbeddingApiError,
    SentenceTransformerEmbedder,
    TransientApiError,
    embed_residuals,
    make_default_embedder,
)

# A config with caching disabled, for the live-embedder contract tests (they care
# only about the embedder, not the cache, and must not touch the filesystem).
_NO_CACHE = ScoringConfig(embedding_cache_dir=None)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _chunk(index: int, text: str, content_hash: str | None = None) -> Chunk:
    # Real Stage-1 hashing is SHA-256 of the text, so distinct text -> distinct
    # hash (important once the cache keys on content_hash).
    h = content_hash or hashlib.sha256(text.encode("utf-8")).hexdigest()
    return Chunk(
        doc_id="d",
        index=index,
        text=text,
        section_path=(),
        page_no=0,
        char_start=0,
        char_end=len(text),
        content_hash=h,
    )


# ===========================================================================
# Embedder contract — against the live embedding server (live_embedder fixture)
# ===========================================================================

def test_live_embedder_satisfies_protocol(live_embedder) -> None:
    assert isinstance(live_embedder, Embedder)


class TestDeterminism:
    # The live server's batched embeddings are reproducible only to ~1e-4: within
    # one physical batch llama.cpp's parallel reductions are not bit-identical,
    # so two identical sequences (or two identical calls) can differ by ~2e-5.
    # 1e-4 sits well above that noise and far below any semantic difference.
    def test_identical_text_identical_vectors(self, live_embedder) -> None:
        out = live_embedder.embed(["the same line", "the same line"])
        assert np.allclose(out[0], out[1], atol=1e-4)

    def test_repeated_calls_are_stable(self, live_embedder) -> None:
        a = live_embedder.embed(["alpha", "beta", "gamma"])
        b = live_embedder.embed(["alpha", "beta", "gamma"])
        assert np.allclose(a, b, atol=1e-4)

    def test_different_text_differs(self, live_embedder) -> None:
        out = live_embedder.embed(["alpha", "completely different prose here"])
        assert not np.allclose(out[0], out[1], atol=1e-3)


class TestOrderAlignment:
    # A real misordering would differ by order ~1, not by the ~1e-4 batch noise,
    # so a loose tolerance still proves row i corresponds to input i.
    def test_output_order_matches_input_order(self, live_embedder) -> None:
        texts = ["one", "two", "three"]
        batched = live_embedder.embed(texts)
        for i, t in enumerate(texts):
            assert np.allclose(batched[i], live_embedder.embed([t])[0], atol=1e-3)

    def test_embed_residuals_aligns_to_chunk_order(self, live_embedder) -> None:
        chunks = [_chunk(0, "first"), _chunk(1, "second"), _chunk(2, "third")]
        out = embed_residuals(chunks, _NO_CACHE, embedder=live_embedder)
        for i, c in enumerate(chunks):
            assert np.allclose(out[i], live_embedder.embed([c.text])[0], atol=1e-3)


class TestShapeAndDtype:
    def test_shape_matches_count_and_dim(self, live_embedder) -> None:
        out = embed_residuals([_chunk(i, f"line number {i}") for i in range(5)],
                              _NO_CACHE, embedder=live_embedder)
        assert out.shape == (5, live_embedder.dim)
        assert live_embedder.dim > 0          # discovered from the live response

    def test_dtype_is_float32(self, live_embedder) -> None:
        out = embed_residuals([_chunk(0, "x")], _NO_CACHE, embedder=live_embedder)
        assert out.dtype == np.float32

    def test_empty_input_returns_zero_rows(self, live_embedder) -> None:
        out = embed_residuals([], _NO_CACHE, embedder=live_embedder)
        assert out.shape[0] == 0

    def test_normalized_rows_are_unit_norm(self, live_embedder) -> None:
        out = live_embedder.embed(["alpha", "beta"])
        norms = np.linalg.norm(out, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-5)


# ===========================================================================
# ApiEmbedder against a mocked HTTP client (no real network)
# ===========================================================================

# A small, fixed dimension the fake API "returns".  ApiEmbedder must discover it
# from the response rather than assume any value.
_API_DIM = 4


class FakeHttpClient:
    """Records requests and returns deterministic, index-tagged embeddings.

    ``embed_fn(text) -> list[float]`` maps a text to its vector.  ``responses``
    can be pre-loaded with exceptions to simulate transient failures (popped per
    call before a normal response is produced).
    """

    def __init__(self, embed_fn=None, fail_times: int = 0,
                 fail_exc: Exception | None = None, shuffle: bool = False) -> None:
        self._embed_fn = embed_fn or (lambda t: [float(len(t)), 1.0, 2.0, 3.0])
        self._fail_times = fail_times
        self._fail_exc = fail_exc or TransientApiError("boom")
        self._shuffle = shuffle
        self.calls: list[list[str]] = []          # the `input` of each call
        self.attempts = 0                          # total post_json invocations

    def post_json(self, url, headers, payload, timeout):  # noqa: D401
        self.attempts += 1
        if self._fail_times > 0:
            self._fail_times -= 1
            raise self._fail_exc
        inputs = payload["input"]
        self.calls.append(list(inputs))
        items = [
            {"index": i, "embedding": self._embed_fn(t)}
            for i, t in enumerate(inputs)
        ]
        if self._shuffle:                          # return out of order on purpose
            items = list(reversed(items))
        return {"data": items, "model": payload["model"]}


def _cfg(monkeypatch, **overrides) -> ScoringConfig:
    """A ScoringConfig wired for ApiEmbedder, with the key env var set."""
    monkeypatch.setenv("LLM_API_KEY", "secret-test-key")
    base = dict(
        api=ApiClientConfig(api_key_env_var="LLM_API_KEY", max_retries=3),
        embedding_model="test-embed",
        embedding_batch_size=2,
    )
    base.update(overrides)
    return ScoringConfig(**base)


class TestApiEmbedderBasics:
    def test_requires_api_key(self, monkeypatch) -> None:
        monkeypatch.delenv("LLM_API_KEY", raising=False)
        with pytest.raises(EmbeddingApiError):
            ApiEmbedder(ScoringConfig(api=ApiClientConfig(api_key_env_var="LLM_API_KEY")))

    def test_keyless_local_server_sends_no_auth_header(self, monkeypatch) -> None:
        # A local OpenAI-compatible server (Ollama, ...) needs no key: with
        # require_api_key=False and no key set, the embedder works and sends
        # no Authorization header.
        monkeypatch.delenv("LLM_API_KEY", raising=False)
        cfg = ScoringConfig(api=ApiClientConfig(
            api_key_env_var="LLM_API_KEY", require_api_key=False))
        client = FakeHttpClient()
        emb = ApiEmbedder(cfg, client=client)
        out = emb.embed(["abc"])
        assert out.shape == (1, _API_DIM)
        assert "Authorization" not in emb._headers

    def test_dimension_taken_from_response(self, monkeypatch) -> None:
        client = FakeHttpClient()
        emb = ApiEmbedder(_cfg(monkeypatch), client=client)
        out = emb.embed(["abc"])
        assert out.shape == (1, _API_DIM)          # discovered, not configured
        assert emb.dim == _API_DIM

    def test_rows_are_l2_normalized(self, monkeypatch) -> None:
        emb = ApiEmbedder(_cfg(monkeypatch), client=FakeHttpClient())
        out = emb.embed(["abc", "defgh"])
        assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-6)


class TestApiEmbedderBatching:
    def test_batches_by_configured_size(self, monkeypatch) -> None:
        client = FakeHttpClient()
        emb = ApiEmbedder(_cfg(monkeypatch), client=client)  # batch_size=2
        emb.embed(["a", "b", "c", "d", "e"])
        # 5 texts, batch_size 2 -> batches of [a,b],[c,d],[e]
        assert client.calls == [["a", "b"], ["c", "d"], ["e"]]

    def test_order_preserved_across_and_within_batches(self, monkeypatch) -> None:
        # Distinct vectors per text; shuffle responses to prove we re-sort by index.
        vecs = {t: [float(i), 0.0, 0.0, 0.0] for i, t in enumerate("abcde")}
        client = FakeHttpClient(embed_fn=lambda t: vecs[t], shuffle=True)
        emb = ApiEmbedder(_cfg(monkeypatch), client=client, normalize=False)
        out = emb.embed(list("abcde"))
        expected = np.asarray([vecs[t] for t in "abcde"], dtype=np.float32)
        assert np.allclose(out, expected)


class TestApiEmbedderRetry:
    def test_retries_then_succeeds(self, monkeypatch) -> None:
        sleeps: list[float] = []
        client = FakeHttpClient(fail_times=2)        # fail twice, then succeed
        emb = ApiEmbedder(_cfg(monkeypatch), client=client,
                          sleep=sleeps.append, backoff_base=0.5)
        out = emb.embed(["x"])
        assert out.shape == (1, _API_DIM)
        assert client.attempts == 3                  # 2 failures + 1 success
        assert sleeps == [0.5, 1.0]                  # exponential backoff

    def test_gives_up_after_max_retries(self, monkeypatch) -> None:
        client = FakeHttpClient(fail_times=99)       # always transient-fails
        emb = ApiEmbedder(_cfg(monkeypatch, api=ApiClientConfig(
            api_key_env_var="LLM_API_KEY", max_retries=2)),
            client=client, sleep=lambda _d: None)
        with pytest.raises(TransientApiError):
            emb.embed(["x"])
        assert client.attempts == 3                  # initial + 2 retries

    def test_non_transient_error_not_retried(self, monkeypatch) -> None:
        client = FakeHttpClient(fail_times=1, fail_exc=EmbeddingApiError("400 bad"))
        emb = ApiEmbedder(_cfg(monkeypatch), client=client, sleep=lambda _d: None)
        with pytest.raises(EmbeddingApiError):
            emb.embed(["x"])
        assert client.attempts == 1                  # permanent error -> no retry


class TestApiEmbedderPrompt:
    def test_prompt_template_wraps_each_text(self, monkeypatch) -> None:
        client = FakeHttpClient()
        cfg = _cfg(monkeypatch, embedding_prompt="title: none | text: {text}")
        emb = ApiEmbedder(cfg, client=client)
        emb.embed(["alpha", "beta"])
        assert client.calls == [
            ["title: none | text: alpha", "title: none | text: beta"]
        ]

    def test_no_prompt_sends_raw_text(self, monkeypatch) -> None:
        client = FakeHttpClient()
        emb = ApiEmbedder(_cfg(monkeypatch), client=client)  # embedding_prompt=None
        emb.embed(["alpha", "beta"])
        assert client.calls == [["alpha", "beta"]]

    def test_prompt_without_placeholder_raises(self, monkeypatch) -> None:
        cfg = _cfg(monkeypatch, embedding_prompt="no placeholder here")
        with pytest.raises(EmbeddingApiError):
            ApiEmbedder(cfg, client=FakeHttpClient())


class TestEmbedResidualsCache:
    def test_cache_hit_prevents_second_api_call(self, monkeypatch, tmp_path) -> None:
        cfg = _cfg(monkeypatch, embedding_cache_dir=str(tmp_path))
        chunks = [_chunk(0, "alpha text"), _chunk(1, "beta text")]

        client1 = FakeHttpClient()
        emb1 = ApiEmbedder(cfg, client=client1)
        first = embed_residuals(chunks, cfg, embedder=emb1)
        assert client1.attempts == 1                 # one batch (size 2)
        assert len(client1.calls[0]) == 2

        # Second run, fresh embedder/client: everything should come from disk.
        client2 = FakeHttpClient()
        emb2 = ApiEmbedder(cfg, client=client2)
        second = embed_residuals(chunks, cfg, embedder=emb2)
        assert client2.attempts == 0                 # no API call: pure cache hit
        assert np.allclose(first, second)

    def test_only_misses_are_requested(self, monkeypatch, tmp_path) -> None:
        cfg = _cfg(monkeypatch, embedding_cache_dir=str(tmp_path))
        a, b = _chunk(0, "alpha text"), _chunk(1, "beta text")

        # Prime the cache with just `a`.
        embed_residuals([a], cfg, embedder=ApiEmbedder(cfg, client=FakeHttpClient()))

        client = FakeHttpClient()
        emb = ApiEmbedder(cfg, client=client)
        embed_residuals([a, b], cfg, embedder=emb)
        # Only the miss (`b`) is sent to the API.
        assert client.calls == [["beta text"]]

class _FakeSTModel:
    """Stand-in for a sentence-transformers model (no download, deterministic)."""

    def __init__(self, dim: int = 8) -> None:
        self._dim = dim

    def get_sentence_embedding_dimension(self) -> int:
        return self._dim

    def encode(self, texts, **kwargs):
        arr = np.asarray(
            [[float(len(t) + i) for i in range(self._dim)] for t in texts],
            dtype=np.float32,
        )
        if kwargs.get("normalize_embeddings"):
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            arr = arr / norms
        return arr


class TestSentenceTransformerEmbedder:
    def test_satisfies_embedder_protocol(self) -> None:
        emb = SentenceTransformerEmbedder("any/model", model=_FakeSTModel())
        assert isinstance(emb, Embedder)

    def test_injected_model_used_no_download(self) -> None:
        emb = SentenceTransformerEmbedder("any/model", model=_FakeSTModel(dim=8))
        out = emb.embed(["alpha", "beta gamma"])
        assert out.shape == (2, 8)
        assert out.dtype == np.float32
        assert emb.dim == 8

    def test_empty_input(self) -> None:
        emb = SentenceTransformerEmbedder("any/model", model=_FakeSTModel(dim=8))
        assert emb.embed([]).shape == (0, 8)

    def test_rows_are_l2_normalized(self) -> None:
        emb = SentenceTransformerEmbedder("any/model", model=_FakeSTModel(dim=8))
        out = emb.embed(["alpha", "beta gamma"])
        assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-6)


class TestBackendDispatch:
    def test_stub_backend_now_raises(self) -> None:
        # The hash-based stub backend was removed; "stub" is no longer valid.
        with pytest.raises(EmbeddingApiError):
            make_default_embedder(ScoringConfig(embedder_backend="stub"))

    def test_api_backend(self, monkeypatch) -> None:
        monkeypatch.setenv("LLM_API_KEY", "k")
        emb = make_default_embedder(ScoringConfig(embedder_backend="api"))
        assert isinstance(emb, ApiEmbedder)

    def test_local_backend_constructs_without_loading_model(self) -> None:
        # Constructing the local backend must not import torch or download
        # weights (the model loads lazily on first embed()).
        emb = make_default_embedder(
            ScoringConfig(embedder_backend="local", embedding_model="any/model"))
        assert isinstance(emb, SentenceTransformerEmbedder)

    def test_unknown_backend_raises(self) -> None:
        with pytest.raises(EmbeddingApiError):
            make_default_embedder(ScoringConfig(embedder_backend="nope"))


class TestEmbedResidualsCacheExtra:
    def test_cache_survives_across_document_pairs(self, monkeypatch, tmp_path) -> None:
        # Same text, different doc_id/index on each "side" -> same content_hash,
        # so the second lookup is a cross-pair cache hit.
        cfg = _cfg(monkeypatch, embedding_cache_dir=str(tmp_path))
        shared = "a shared paragraph"
        embed_residuals([_chunk(0, shared)], cfg,
                        embedder=ApiEmbedder(cfg, client=FakeHttpClient()))

        client = FakeHttpClient()
        c = Chunk(doc_id="other", index=7, text=shared, section_path=(),
                  page_no=0, char_start=0, char_end=len(shared),
                  content_hash=hashlib.sha256(shared.encode()).hexdigest())
        embed_residuals([c], cfg, embedder=ApiEmbedder(cfg, client=client))
        assert client.attempts == 0                  # served from the prior pair's cache

    def test_different_prompt_does_not_collide_in_cache(self, monkeypatch, tmp_path) -> None:
        # Same text + model but different prompt must NOT reuse the cached vector:
        # the prompt is part of the cache namespace.
        text = "a shared paragraph"
        cfg_a = _cfg(monkeypatch, embedding_cache_dir=str(tmp_path),
                     embedding_prompt="title: none | text: {text}")
        embed_residuals([_chunk(0, text)], cfg_a,
                        embedder=ApiEmbedder(cfg_a, client=FakeHttpClient()))

        cfg_b = _cfg(monkeypatch, embedding_cache_dir=str(tmp_path),
                     embedding_prompt="query: {text}")
        client = FakeHttpClient()
        embed_residuals([_chunk(0, text)], cfg_b,
                        embedder=ApiEmbedder(cfg_b, client=client))
        assert client.attempts == 1                  # cache miss: different prompt
