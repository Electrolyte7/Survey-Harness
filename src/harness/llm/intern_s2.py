from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from typing import Any

import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from ..config import Settings


class InternS2Error(Exception):
    """Base exception for Intern-S2 adapter failures."""


class InternS2ConfigError(InternS2Error):
    """Raised when required Intern-S2 configuration is missing."""


class InternS2RequestError(InternS2Error):
    """Raised when the local request is invalid before API I/O."""


class InternS2AuthError(InternS2Error):
    """Raised for authentication failures."""


class InternS2RateLimitError(InternS2Error):
    """Raised when the API reports rate limiting."""


class InternS2TimeoutError(InternS2Error):
    """Raised when the API request times out."""


class InternS2APIError(InternS2Error):
    """Raised for non-retryable API failures."""


class InternS2MalformedResponseError(InternS2Error):
    """Raised when the API response cannot be normalized."""


@dataclass(frozen=True)
class LLMToolCall:
    id: str
    name: str
    arguments_json: str
    arguments: dict[str, Any] | None
    raw: dict[str, Any]


@dataclass(frozen=True)
class LLMResponse:
    content: str
    tool_calls: list[LLMToolCall]
    finish_reason: str
    model: str
    metadata: dict[str, Any]
    raw: dict[str, Any]


class InternS2Client:
    def __init__(self, settings: Settings, session: Any | None = None) -> None:
        if not settings.intern_api_key:
            raise InternS2ConfigError("INTERN_API_KEY or INTERN_S2_API_KEY is required.")
        self.settings = settings
        self.api_url = settings.intern_api_url
        self.api_key = settings.intern_api_key
        self.model = settings.intern_model
        self.timeout = settings.intern_timeout
        # requests.Session is NOT thread-safe. When this client is shared across
        # threads (e.g. via InternS2ClientPool under the concurrent card/write/
        # verify stages), a shared Session interleaves/corrupts response bodies,
        # which surfaces downstream as malformed JSON. So each thread gets its
        # own Session, unless a session was explicitly injected (tests).
        self._injected_session = session
        self._local = threading.local()

    @property
    def session(self) -> Any:
        if self._injected_session is not None:
            return self._injected_session
        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = requests.Session()
            self._local.session = sess
        return sess

    def chat(self, prompt: str) -> str:
        response = self.complete(
            messages=[
                {
                    "role": "system",
                    "content": "You are a careful academic survey planning assistant.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        return response.content

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        stream: bool = False,
        extra: dict[str, Any] | None = None,
    ) -> LLMResponse:
        if tools and stream:
            raise InternS2RequestError("Intern-S2 tool calls do not support stream=True.")

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }
        if self.model.lower() in {"intern-s2-preview", "intern-s1-pro", "intern-s1", "intern-s1-mini"}:
            payload["thinking_mode"] = self.settings.intern_thinking_mode
        if tools:
            payload["tools"] = tools
        if temperature is not None:
            payload["temperature"] = temperature
        if top_p is not None:
            payload["top_p"] = top_p
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if stream:
            payload["stream"] = True
        if extra:
            payload.update(extra)

        data = self._post_json(payload)
        return self._normalize_response(data)

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=2, min=2, max=30),
        retry=retry_if_exception_type(
            (requests.RequestException, InternS2TimeoutError, InternS2RateLimitError)
        ),
        reraise=True,
    )
    def _post_json(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        try:
            response = self.session.post(
                self.api_url,
                headers=headers,
                json=payload,
                timeout=self.timeout,
            )
        except requests.Timeout as exc:
            raise InternS2TimeoutError(f"Intern-S2 request timed out after {self.timeout}s.") from exc
        except requests.RequestException as exc:
            raise InternS2APIError(f"Failed to call Intern-S2 API at {self.api_url}: {exc}") from exc

        if response.status_code in {401, 403}:
            raise InternS2AuthError(_format_http_error(response))
        # Intern-S2 signals rate limiting as HTTP 400 with code -20048 / a "频繁"
        # (too frequent) message, NOT the standard 429. Treat both as a
        # retryable rate-limit so the tenacity backoff kicks in instead of
        # failing straight to a fallback.
        if response.status_code == 429 or _is_rate_limited(response):
            raise InternS2RateLimitError(_format_http_error(response))
        if response.status_code >= 400:
            raise InternS2APIError(_format_http_error(response))

        try:
            data = response.json()
        except ValueError as exc:
            raise InternS2MalformedResponseError(
                f"Intern-S2 API returned non-JSON response: {response.text}"
            ) from exc
        if not isinstance(data, dict):
            raise InternS2MalformedResponseError(f"Intern-S2 API returned non-object JSON: {data!r}")
        return data

    def _normalize_response(self, data: dict[str, Any]) -> LLMResponse:
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise InternS2MalformedResponseError(f"Intern-S2 response missing choices: {data}")
        first = choices[0]
        if not isinstance(first, dict):
            raise InternS2MalformedResponseError(f"Intern-S2 choice is not an object: {first!r}")
        message = first.get("message")
        if not isinstance(message, dict):
            raise InternS2MalformedResponseError(f"Intern-S2 response missing message: {data}")

        content = message.get("content") or ""
        tool_calls = [_parse_tool_call(raw) for raw in message.get("tool_calls") or []]
        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            finish_reason=first.get("finish_reason") or "",
            model=data.get("model") or self.model,
            metadata=data.get("metadata") or {},
            raw=data,
        )


def _parse_tool_call(raw: dict[str, Any]) -> LLMToolCall:
    function = raw.get("function") or {}
    arguments_json = function.get("arguments") or "{}"
    arguments: dict[str, Any] | None
    try:
        parsed = json.loads(arguments_json)
        arguments = parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        arguments = None
    return LLMToolCall(
        id=str(raw.get("id") or ""),
        name=str(function.get("name") or ""),
        arguments_json=arguments_json,
        arguments=arguments,
        raw=raw,
    )


def _format_http_error(response: Any) -> str:
    return f"Intern-S2 API returned HTTP {response.status_code}: {response.text}"


# Intern-S2 rate-limit markers seen on HTTP 400 (not the standard 429).
_RATE_LIMIT_MARKERS = ("-20048", "频繁", "too frequent", "rate limit", "rate_limit")


def _is_rate_limited(response: Any) -> bool:
    if response.status_code != 400:
        return False
    body = (getattr(response, "text", "") or "").lower()
    return any(marker.lower() in body for marker in _RATE_LIMIT_MARKERS)
