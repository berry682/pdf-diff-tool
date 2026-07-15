"""Tests for stage3_adjudication.llm.ChatClient — payload, parsing, retry, and auth headers.

The HTTP transport is mocked (``FakeHttpClient``); we assert on the request the
client builds and how it treats responses/errors — no server involved.
"""

from __future__ import annotations

import pytest

from stage2_scoring.config import ApiClientConfig
from stage3_adjudication.config import Stage3Config
from stage3_adjudication.llm import (
    ChatClient,
    LLMApiError,
    LLMResponseError,
    TransientLLMApiError,
)


class FakeHttpClient:
    """Records posts and replays queued responses/exceptions in order."""

    def __init__(self, responses) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def post_json(self, url, headers, payload, timeout):  # type: ignore[no-untyped-def]
        self.calls.append({"url": url, "headers": headers, "payload": payload,
                            "timeout": timeout})
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _ok(content: str) -> dict:
    """A well-formed chat envelope carrying ``content``."""
    return {"choices": [{"message": {"content": content}}]}


def _config(**overrides) -> Stage3Config:
    base = dict(
        api=ApiClientConfig(api_base_url="http://local/v1", require_api_key=False),
        llm_model="test-model",
        temperature=0.0,
        max_tokens=64,
        verdict_cache_dir=None,
    )
    base.update(overrides)
    return Stage3Config(**base)


_SCHEMA = {"type": "object", "properties": {"x": {"type": "boolean"}},
           "required": ["x"], "additionalProperties": False}


class TestPayload:
    def test_request_shape(self) -> None:
        http = FakeHttpClient([_ok('{"x": true}')])
        client = ChatClient(_config(), client=http)
        out = client.complete_json([{"role": "user", "content": "hi"}], _SCHEMA, "verdict")

        assert out == {"x": True}
        call = http.calls[0]
        assert call["url"] == "http://local/v1/chat/completions"
        p = call["payload"]
        assert p["model"] == "test-model"
        assert p["temperature"] == 0.0
        assert p["max_tokens"] == 64
        assert p["messages"] == [{"role": "user", "content": "hi"}]
        rf = p["response_format"]
        assert rf["type"] == "json_schema"
        assert rf["json_schema"]["name"] == "verdict"
        assert rf["json_schema"]["strict"] is True
        assert rf["json_schema"]["schema"] == _SCHEMA


class TestAuthHeader:
    def test_keyless_local_sends_no_authorization(self) -> None:
        http = FakeHttpClient([_ok('{"x": true}')])
        client = ChatClient(_config(), client=http)
        client.complete_json([], _SCHEMA, "v")
        assert "Authorization" not in http.calls[0]["headers"]

    def test_missing_required_key_raises(self, monkeypatch) -> None:
        monkeypatch.delenv("LLM_API_KEY", raising=False)
        cfg = _config(api=ApiClientConfig(api_base_url="http://x/v1",
                                          require_api_key=True))
        with pytest.raises(LLMApiError):
            ChatClient(cfg, client=FakeHttpClient([]))

    def test_present_key_sends_bearer(self, monkeypatch) -> None:
        monkeypatch.setenv("LLM_API_KEY", "secret-123")
        cfg = _config(api=ApiClientConfig(api_base_url="http://x/v1",
                                          require_api_key=True))
        http = FakeHttpClient([_ok('{"x": true}')])
        ChatClient(cfg, client=http).complete_json([], _SCHEMA, "v")
        assert http.calls[0]["headers"]["Authorization"] == "Bearer secret-123"


class TestRetry:
    def test_retries_transient_then_succeeds(self) -> None:
        sleeps: list[float] = []
        http = FakeHttpClient([
            TransientLLMApiError("boom"),
            TransientLLMApiError("boom"),
            _ok('{"x": true}'),
        ])
        client = ChatClient(_config(), client=http, sleep=sleeps.append,
                            backoff_base=0.5)
        out = client.complete_json([], _SCHEMA, "v")
        assert out == {"x": True}
        assert len(http.calls) == 3
        assert sleeps == [0.5, 1.0]  # exponential backoff

    def test_exhausts_retries_and_raises(self) -> None:
        # max_retries=3 -> 4 attempts total, all transient.
        http = FakeHttpClient([TransientLLMApiError("boom")] * 4)
        client = ChatClient(_config(api=ApiClientConfig(
            api_base_url="http://local/v1", require_api_key=False, max_retries=3,
        )), client=http, sleep=lambda _: None)
        with pytest.raises(TransientLLMApiError):
            client.complete_json([], _SCHEMA, "v")
        assert len(http.calls) == 4

    def test_permanent_error_not_retried(self) -> None:
        http = FakeHttpClient([LLMApiError("400 bad request"), _ok('{"x": true}')])
        client = ChatClient(_config(), client=http, sleep=lambda _: None)
        with pytest.raises(LLMApiError):
            client.complete_json([], _SCHEMA, "v")
        assert len(http.calls) == 1  # no retry on a permanent error


class TestResponseParsing:
    def test_malformed_envelope_raises(self) -> None:
        http = FakeHttpClient([{"unexpected": "shape"}])
        client = ChatClient(_config(), client=http)
        with pytest.raises(LLMResponseError):
            client.complete_json([], _SCHEMA, "v")

    def test_content_not_json_raises(self) -> None:
        http = FakeHttpClient([_ok("this is not json")])
        client = ChatClient(_config(), client=http)
        with pytest.raises(LLMResponseError):
            client.complete_json([], _SCHEMA, "v")

    def test_content_json_but_not_object_raises(self) -> None:
        http = FakeHttpClient([_ok("[1, 2, 3]")])
        client = ChatClient(_config(), client=http)
        with pytest.raises(LLMResponseError):
            client.complete_json([], _SCHEMA, "v")
