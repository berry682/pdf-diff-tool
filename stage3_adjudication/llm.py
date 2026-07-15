"""Chat-completions client for the Stage-3 adjudicator.

Mirrors :class:`stage2_scoring.embed.ApiEmbedder`: a swappable :class:`HttpClient` Protocol
(so tests inject a fake transport), a stdlib-only default backed by ``urllib`` (no
new deps), exponential-backoff retry on transient failures, and keyless-local
support.  It calls ``/chat/completions`` instead of ``/embeddings``.

The client asks for **JSON-schema-constrained output** (``response_format`` of type
``json_schema``, ``strict``) so the model's reply is always valid, parseable JSON —
verified to work on the served Gemma (llama.cpp with ``--jinja``).  The parsed JSON
object is returned; a reply that is somehow not valid JSON raises
:class:`LLMResponseError` rather than being silently dropped.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Protocol, runtime_checkable

from stage3_adjudication.config import Stage3Config


class LLMApiError(RuntimeError):
    """A non-retryable failure from the chat API (e.g. 400/401/404)."""


class TransientLLMApiError(LLMApiError):
    """A retryable failure (network error, timeout, 429, or 5xx)."""


class LLMResponseError(LLMApiError):
    """The API replied, but its content was not the expected JSON object."""


@runtime_checkable
class HttpClient(Protocol):
    """Minimal HTTP transport so :class:`ChatClient` can be mocked in tests."""

    def post_json(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout: float,
    ) -> dict[str, Any]:
        """POST ``payload`` as JSON and return the parsed JSON response.

        Implementations must raise :class:`TransientLLMApiError` for retryable
        failures and :class:`LLMApiError` for permanent ones.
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
                raise TransientLLMApiError(f"HTTP {e.code} from chat API") from e
            raise LLMApiError(f"HTTP {e.code} from chat API") from e
        except (urllib.error.URLError, TimeoutError) as e:  # network / timeout
            raise TransientLLMApiError(f"network error calling chat API: {e}") from e
        return json.loads(body)


class ChatClient:
    """A JSON-returning chat client for a remote OR local OpenAI-compatible server.

    Uses ``config.api`` for the endpoint and credentials (the key is read from the
    env var *named* by ``config.api.api_key_env_var`` — never stored on the instance
    or in a snapshot) and ``config.llm_model`` for the model.  Requests are retried
    with exponential backoff on transient errors.
    """

    def __init__(
        self,
        config: Stage3Config,
        *,
        client: HttpClient | None = None,
        sleep: Callable[[float], None] = time.sleep,
        backoff_base: float = 0.5,
    ) -> None:
        api = config.api
        self._url = api.api_base_url.rstrip("/") + "/chat/completions"
        self._model = config.llm_model
        self._temperature = config.temperature
        self._max_tokens = config.max_tokens
        self._timeout = api.request_timeout
        self._max_retries = api.max_retries
        self._client = client if client is not None else _UrllibHttpClient()
        self._sleep = sleep
        self._backoff_base = backoff_base

        key = os.environ.get(api.api_key_env_var)
        if key:
            self._headers = {"Authorization": f"Bearer {key}"}
        elif api.require_api_key:
            raise LLMApiError(
                f"API key env var {api.api_key_env_var!r} is not set; cannot call "
                "the chat endpoint (set api.require_api_key=False for a keyless "
                "local server such as llama.cpp)"
            )
        else:
            self._headers = {}  # keyless local server

    def _request_with_retry(self, payload: dict[str, Any]) -> dict[str, Any]:
        """POST one request, retrying transient errors with exponential backoff."""
        delay = self._backoff_base
        last: TransientLLMApiError | None = None
        for attempt in range(self._max_retries + 1):
            try:
                return self._client.post_json(
                    self._url, self._headers, payload, self._timeout
                )
            except TransientLLMApiError as e:
                last = e
                if attempt >= self._max_retries:
                    break
                self._sleep(delay)
                delay *= 2
        assert last is not None
        raise last

    def complete_json(
        self,
        messages: list[dict[str, str]],
        schema: dict[str, Any],
        schema_name: str,
    ) -> dict[str, Any]:
        """Run one chat completion constrained to ``schema``; return the parsed JSON.

        Args:
            messages: OpenAI-style chat messages (system/user).
            schema: a JSON Schema object the reply must satisfy.
            schema_name: a name for the schema (required by the ``json_schema``
                response format).

        Returns:
            The model's reply parsed as a Python dict.

        Raises:
            LLMResponseError: the response envelope or content was malformed / not
                the expected JSON object.
            TransientLLMApiError / LLMApiError: transport-level failures.
        """
        payload = {
            "model": self._model,
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
            "messages": messages,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True, "schema": schema},
            },
        }
        resp = self._request_with_retry(payload)
        try:
            content = resp["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise LLMResponseError(f"unexpected chat response envelope: {resp!r}") from e
        try:
            parsed = json.loads(content)
        except (json.JSONDecodeError, TypeError) as e:
            raise LLMResponseError(
                f"chat content was not valid JSON: {content!r}"
            ) from e
        if not isinstance(parsed, dict):
            raise LLMResponseError(f"chat content was not a JSON object: {parsed!r}")
        return parsed
