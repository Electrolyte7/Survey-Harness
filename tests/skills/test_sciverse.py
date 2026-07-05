from __future__ import annotations

import json
from typing import Any

from src.harness.skills.adapters.sciverse import SciverseClient, build_sciverse_tools


class FakeResponse:
    def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload)
        self.content = b"image-bytes"
        self.headers = {"content-type": "image/png"}

    def json(self) -> dict[str, Any]:
        return self._payload


class FakeSession:
    def __init__(self, response: FakeResponse) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def post(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"method": "POST", "url": url, **kwargs})
        return self.response

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"method": "GET", "url": url, **kwargs})
        return self.response


def test_semantic_search_posts_to_sciverse_api_with_token() -> None:
    session = FakeSession(
        FakeResponse(
            200,
            {"hits": [{"doc_id": "d1", "chunk_id": "c1", "text": "World models", "score": 0.9}]},
        )
    )
    client = SciverseClient(base_url="https://api.sciverse.space", token="token", session=session)

    result = client.semantic_search({"query": "world models", "top_k": 3})

    assert result["ok"] is True
    assert result["hits"][0]["doc_id"] == "d1"
    call = session.calls[0]
    assert call["url"] == "https://api.sciverse.space/agentic-search"
    assert call["headers"]["Authorization"] == "Bearer token"
    assert call["json"] == {"query": "world models", "top_k": 3}


def test_list_catalog_uses_official_meta_catalog_get_endpoint() -> None:
    session = FakeSession(FakeResponse(200, {"catalog": []}))
    client = SciverseClient(base_url="https://api.sciverse.space", token="token", session=session)

    result = client.list_catalog({"include_sample_values": True})

    assert result["ok"] is True
    call = session.calls[0]
    assert call["method"] == "GET"
    assert call["url"] == "https://api.sciverse.space/meta-catalog"
    assert call["params"] == {"include_sample_values": True}


def test_timeout_reads_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("SCIVERSE_TIMEOUT_SECONDS", "47")
    client = SciverseClient(base_url="https://api.sciverse.space", token="token")

    assert client.timeout == 47


def test_build_sciverse_tools_registers_five_tools_and_expanded_schema() -> None:
    tools = build_sciverse_tools(SciverseClient(base_url="https://api.sciverse.space", token="token"))
    schema_by_name = {tool.name: tool.to_openai_tool()["function"]["parameters"] for tool in tools}

    assert set(schema_by_name) == {
        "sciverse_list_catalog",
        "sciverse_search_papers",
        "sciverse_semantic_search",
        "sciverse_read_content",
        "sciverse_get_resource",
    }
    search_schema = schema_by_name["sciverse_search_papers"]
    assert "year_to" in search_schema["properties"]
    assert "publication_types" in search_schema["properties"]
    assert "venues" in search_schema["properties"]
    assert "fields_of_study" in search_schema["properties"]
    assert "keywords" in search_schema["properties"]
    assert "doi" in search_schema["properties"]
    assert "open_access" in search_schema["properties"]
    assert search_schema["properties"]["page_size"]["default"] == 50

    semantic_schema = schema_by_name["sciverse_semantic_search"]
    assert semantic_schema["properties"]["mode"]["default"] == "quality"
    assert semantic_schema["properties"]["top_k"]["default"] == 20
