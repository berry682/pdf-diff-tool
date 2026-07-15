"""Shared fixtures for the Stage-3 test suite.

Two kinds of tests live here:

* **transport-mocked** — drive :class:`~stage3_adjudication.adjudicate` / :class:`~stage3_adjudication.llm`
  through fakes (no server).  See ``FakeChatClient`` (a stand-in for
  :class:`~stage3_adjudication.llm.ChatClient`) and the package builders below.
* **live** — talk to the real local Gemma adjudicator (llama.cpp, keyless,
  OpenAI-compatible).  These are gated on the server being reachable via
  ``live_llm_server`` and skip with an actionable message otherwise.

Start the adjudicator with (ports per the project setup — embedder on 8080, LLM
on 8001)::

    llama-server --model gemma-4-12B-it-qat-...gguf --mmproj ...mmproj-BF16.gguf \\
        --jinja --reasoning off -c 32768 -ngl 99 --port 8001
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

import pytest

from stage1_ingestion.models import Chunk
from stage2_scoring.config import ApiClientConfig
from stage2_scoring.types import (
    KIND_SELECT,
    KIND_VERIFY,
    LABEL_UNCHANGED,
    Candidate,
    LLMPackage,
    MatchPair,
    ScoringResult,
    Verdict,
)
from stage3_adjudication.config import Stage3Config

# --- Live server coordinates (the local llama.cpp Gemma endpoint) -------------
LIVE_LLM_BASE_URL = "http://127.0.0.1:8001/v1"


def _reachable(base_url: str, timeout: float = 3.0) -> bool:
    """True if the server answers ``GET /v1/models`` with a 2xx."""
    try:
        with urllib.request.urlopen(
            base_url.rstrip("/") + "/models", timeout=timeout
        ) as resp:
            return 200 <= resp.status < 300
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def _first_model_id(base_url: str, timeout: float = 3.0) -> str | None:
    """Return the first model id the server advertises, or None."""
    try:
        with urllib.request.urlopen(
            base_url.rstrip("/") + "/models", timeout=timeout
        ) as resp:
            data = json.loads(resp.read())
        models = data.get("data") or []
        return models[0]["id"] if models else None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError):
        return None


@pytest.fixture(scope="session")
def live_llm_server() -> str:
    """Session guard: skip the live-adjudicator tests if the server is down."""
    if not _reachable(LIVE_LLM_BASE_URL):
        pytest.skip(
            f"live LLM server not reachable at {LIVE_LLM_BASE_URL}; start the local "
            "Gemma adjudicator (llama.cpp, --jinja, --port 8001)."
        )
    return LIVE_LLM_BASE_URL


@pytest.fixture(scope="session")
def live_llm_model(live_llm_server) -> str:
    """The served model id (llama.cpp ignores it, but we send the real one)."""
    return _first_model_id(live_llm_server) or "local-gemma"


@pytest.fixture
def live_llm_config(live_llm_server, live_llm_model):
    """A factory for a :class:`Stage3Config` bound to the live adjudicator.

    Caching is disabled by default so live tests genuinely call the model; pass
    ``verdict_cache_dir=...`` to override.  Any field can be overridden.
    """
    def factory(**overrides) -> Stage3Config:
        base = dict(
            api=ApiClientConfig(api_base_url=live_llm_server, require_api_key=False,
                                request_timeout=120.0),
            llm_model=live_llm_model,
            verdict_cache_dir=None,
        )
        base.update(overrides)
        return Stage3Config(**base)

    return factory


# ---------------------------------------------------------------------------
# Transport-mocked fakes
# ---------------------------------------------------------------------------

class FakeChatClient:
    """A stand-in for :class:`~stage3_adjudication.llm.ChatClient`.

    ``complete_json`` returns queued verdicts in order (or a single fixed verdict),
    and records every ``(messages, schema, schema_name)`` call for assertions.
    """

    def __init__(self, verdicts=None, *, default: dict | None = None) -> None:
        self._queue = list(verdicts or [])
        self._default = default
        self.calls: list[tuple] = []

    def complete_json(self, messages, schema, schema_name):  # type: ignore[no-untyped-def]
        self.calls.append((messages, schema, schema_name))
        if self._queue:
            return self._queue.pop(0)
        if self._default is not None:
            return dict(self._default)
        raise AssertionError("FakeChatClient ran out of queued verdicts")


# ---------------------------------------------------------------------------
# Builders for hand-made Stage-2 inputs
# ---------------------------------------------------------------------------

def make_verify_package(pkg_id="O1", *, source_index=1, cand_index=1,
                        source_text="original text", cand_text="revision text",
                        cosine=0.85) -> LLMPackage:
    return LLMPackage(
        pkg_id, KIND_VERIFY, "orig", source_index, source_text,
        [Candidate("rev", cand_index, cand_text, cosine=cosine, rank=1, lexical=0.5)],
    )


def make_select_package(pkg_id="O2", *, source_doc_id="orig", source_index=2,
                        source_text="ambiguous source", candidates=None) -> LLMPackage:
    if candidates is None:
        cand_doc = "rev" if source_doc_id == "orig" else "orig"
        candidates = [
            Candidate(cand_doc, 5, "candidate one", cosine=0.72, rank=1),
            Candidate(cand_doc, 6, "candidate two", cosine=0.66, rank=2),
        ]
    return LLMPackage(pkg_id, KIND_SELECT, source_doc_id, source_index,
                      source_text, candidates)


def make_scoring_result(*, unchanged=None, added=None, removed=None,
                        verify=None, select=None) -> ScoringResult:
    """A minimal ScoringResult carrying whatever buckets/packages a test needs."""
    r = ScoringResult.empty("orig", "rev", config={}, created_at="t")
    r.unchanged = list(unchanged or [])
    r.added = list(added or [])
    r.removed = list(removed or [])
    r.verify_packages = list(verify or [])
    r.select_packages = list(select or [])
    return r


# Re-exported names the tests reach for.
__all__ = [
    "FakeChatClient", "make_verify_package", "make_select_package",
    "make_scoring_result", "Chunk", "MatchPair", "Verdict", "LABEL_UNCHANGED",
]
