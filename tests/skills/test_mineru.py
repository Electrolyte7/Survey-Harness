from __future__ import annotations

import json
from typing import Any

from src.harness.skills.adapters.mineru import MinerUClient, build_mineru_tools


class FakeResponse:
    def __init__(self, status_code: int, payload: dict[str, Any], text: str | None = None) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text if text is not None else json.dumps(payload)

    def json(self) -> dict[str, Any]:
        return self._payload


class FakeSession:
    def __init__(self, responses: list[FakeResponse]) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

    def post(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"method": "POST", "url": url, **kwargs})
        return self.responses.pop(0)

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"method": "GET", "url": url, **kwargs})
        return self.responses.pop(0)


def test_parse_url_agent_submits_and_polls_markdown_result() -> None:
    session = FakeSession(
        [
            FakeResponse(200, {"code": 0, "data": {"task_id": "task-1"}, "msg": "ok"}),
            FakeResponse(
                200,
                {
                    "code": 0,
                    "data": {"task_id": "task-1", "state": "done", "markdown_url": "https://cdn/full.md"},
                    "msg": "ok",
                },
            ),
            FakeResponse(200, {}, text="# Parsed markdown"),
        ]
    )
    client = MinerUClient(base_url="https://mineru.net", session=session)

    result = client.parse_url({"url": "https://example.com/a.pdf", "poll": True})

    assert result["ok"] is True
    assert result["task_id"] == "task-1"
    assert result["markdown"] == "# Parsed markdown"
    assert session.calls[0]["url"] == "https://mineru.net/api/v1/agent/parse/url"
    assert session.calls[1]["url"] == "https://mineru.net/api/v1/agent/parse/task-1"


def test_build_mineru_tools_registers_three_tools() -> None:
    tools = build_mineru_tools(MinerUClient(base_url="https://mineru.net"))

    assert {tool.name for tool in tools} == {
        "mineru_parse_url",
        "mineru_parse_file",
        "mineru_get_result",
    }
