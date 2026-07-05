from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.harness.config import Settings
from src.harness.llm.intern_s2 import (
    InternS2Client,
    InternS2RequestError,
    LLMResponse,
)


class FakeResponse:
    def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self) -> dict[str, Any]:
        return self._payload


class FakeSession:
    def __init__(self, response: FakeResponse) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def post(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"url": url, **kwargs})
        return self.response


def make_settings(**overrides: Any) -> Settings:
    defaults = {
        "intern_api_base": "https://chat.intern-ai.org.cn",
        "intern_api_endpoint": "/api/v1/chat/completions",
        "intern_api_key": "unit-test-key",
        "intern_model": "intern-s2-preview",
        "intern_timeout": 60,
        "intern_thinking_mode": False,
        "intern_max_retries": 1,
        "output_dir": Path("outputs"),
        "log_dir": Path("logs"),
    }
    defaults.update(overrides)
    return Settings(**defaults)


def test_complete_sends_official_model_messages_and_thinking_mode() -> None:
    session = FakeSession(
        FakeResponse(
            200,
            {
                "model": "intern-s2-preview",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "hello"},
                        "finish_reason": "stop",
                    }
                ],
                "metadata": {"reasoning_used": True},
            },
        )
    )
    client = InternS2Client(settings=make_settings(), session=session)

    response = client.complete(messages=[{"role": "user", "content": "hi"}])

    assert isinstance(response, LLMResponse)
    assert response.content == "hello"
    assert response.finish_reason == "stop"
    call = session.calls[0]
    assert call["url"] == "https://chat.intern-ai.org.cn/api/v1/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer unit-test-key"
    assert call["json"]["model"] == "intern-s2-preview"
    assert call["json"]["thinking_mode"] is False
    assert call["json"]["messages"] == [{"role": "user", "content": "hi"}]


def test_complete_round_robins_multiple_api_keys() -> None:
    session = FakeSession(
        FakeResponse(
            200,
            {
                "model": "intern-s2-preview",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )
    )
    client = InternS2Client(
        settings=make_settings(intern_api_key="key-a", intern_api_keys=["key-a", "key-b", "key-c"]),
        session=session,
    )

    for _ in range(4):
        client.complete(messages=[{"role": "user", "content": "hi"}])

    assert [call["headers"]["Authorization"] for call in session.calls] == [
        "Bearer key-a",
        "Bearer key-b",
        "Bearer key-c",
        "Bearer key-a",
    ]


def test_complete_rejects_streaming_with_tools_before_network_call() -> None:
    session = FakeSession(FakeResponse(200, {"choices": []}))
    client = InternS2Client(settings=make_settings(), session=session)

    with pytest.raises(InternS2RequestError, match="stream"):
        client.complete(
            messages=[{"role": "user", "content": "use a tool"}],
            tools=[{"type": "function", "function": {"name": "x", "parameters": {"type": "object"}}}],
            stream=True,
        )

    assert session.calls == []


def test_complete_parses_tool_calls_and_arguments() -> None:
    session = FakeSession(
        FakeResponse(
            200,
            {
                "model": "intern-s2-preview",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call-1",
                                    "type": "function",
                                    "function": {
                                        "name": "sciverse_semantic_search",
                                        "arguments": "{\"query\":\"world models\",\"top_k\":3}",
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
            },
        )
    )
    client = InternS2Client(settings=make_settings(), session=session)

    response = client.complete(messages=[{"role": "user", "content": "find papers"}])

    assert response.finish_reason == "tool_calls"
    assert response.content == ""
    assert len(response.tool_calls) == 1
    call = response.tool_calls[0]
    assert call.id == "call-1"
    assert call.name == "sciverse_semantic_search"
    assert call.arguments == {"query": "world models", "top_k": 3}


def test_chat_preserves_existing_prompt_string_interface() -> None:
    session = FakeSession(
        FakeResponse(
            200,
            {
                "model": "intern-s2-preview",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "{\"ok\": true}"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )
    )
    client = InternS2Client(settings=make_settings(), session=session)

    assert client.chat("TOPIC: World Models") == "{\"ok\": true}"
    messages = session.calls[0]["json"]["messages"]
    assert messages[0]["role"] == "system"
    assert messages[1] == {"role": "user", "content": "TOPIC: World Models"}
