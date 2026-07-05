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


def test_search_papers_accepts_rich_survey_metadata_arguments() -> None:
    session = FakeSession(FakeResponse(200, {"results": [{"title": "Survey paper"}]}))
    client = SciverseClient(base_url="https://api.sciverse.space", token="token", session=session)

    result = client.search_papers(
        {
            "query": "automated literature review agents",
            "year_from": 2020,
            "year_to": 2026,
            "publication_types": ["article", "review"],
            "venues": ["Nature Machine Intelligence"],
            "fields_of_study": ["Computer Science"],
            "doi": "10.1000/example",
            "open_access": True,
            "sort_by": "relevance",
            "page": 2,
            "page_size": 50,
        }
    )

    assert result["ok"] is True
    assert session.calls[0]["url"] == "https://api.sciverse.space/meta-search"
    assert session.calls[0]["json"]["year_to"] == 2026
    assert session.calls[0]["json"]["publication_types"] == ["article", "review"]
    assert session.calls[0]["json"]["open_access"] is True
    assert session.calls[0]["json"]["page_size"] == 50


def test_list_catalog_uses_official_meta_catalog_get_endpoint() -> None:
    session = FakeSession(FakeResponse(200, {"catalog": []}))
    client = SciverseClient(base_url="https://api.sciverse.space", token="token", session=session)

    result = client.list_catalog({"include_sample_values": True})

    assert result["ok"] is True
    call = session.calls[0]
    assert call["method"] == "GET"
    assert call["url"] == "https://api.sciverse.space/meta-catalog"
    assert call["params"] == {"include_sample_values": True}


def test_read_content_rejects_metadata_unique_id_before_api_call() -> None:
    session = FakeSession(FakeResponse(200, {"content": "should not be called"}))
    client = SciverseClient(base_url="https://api.sciverse.space", token="token", session=session)

    result = client.read_content({"doc_id": "paper:10.1000/example", "offset": 0})

    assert result["ok"] is False
    assert result["error_type"] == "InvalidDocId"
    assert "unique_id" in result["message"]
    assert "Next call should be" in result["message"]
    assert "sciverse_semantic_search" in result["message"]
    assert result["invalid_identifier_type"] == "metadata_unique_id"
    assert result["recommended_next_tool"] == "sciverse_semantic_search"
    assert result["recommended_arguments"]["top_k"] == 20
    assert result["recommended_arguments"]["mode"] == "quality"
    assert session.calls == []


def test_build_sciverse_tools_registers_five_tools() -> None:
    tools = build_sciverse_tools(SciverseClient(base_url="https://api.sciverse.space", token="token"))

    assert {tool.name for tool in tools} == {
        "sciverse_list_catalog",
        "sciverse_search_papers",
        "sciverse_semantic_search",
        "sciverse_read_content",
        "sciverse_get_resource",
    }


def test_sciverse_tool_descriptions_explain_flexible_survey_retrieval_workflow() -> None:
    tools = {tool.name: tool.to_openai_tool()["function"] for tool in build_sciverse_tools()}

    metadata = tools["sciverse_search_papers"]
    assert "metadata-first" in metadata["description"]
    metadata_props = metadata["parameters"]["properties"]
    assert "year_to" in metadata_props
    assert "publication_types" in metadata_props
    assert "fields_of_study" in metadata_props
    assert "sort_by" in metadata_props
    assert metadata_props["page_size"]["default"] == 50

    semantic = tools["sciverse_semantic_search"]
    assert "query expansion" in semantic["description"]
    assert "top_k" in semantic["description"]
    assert "doc_id" in semantic["description"]
    semantic_props = semantic["parameters"]["properties"]
    assert semantic_props["top_k"]["default"] == 20
    assert "Use 20-50" in semantic_props["top_k"]["description"]

    content = tools["sciverse_read_content"]
    assert "after search hits" in content["description"]
    assert "doc_id" in content["description"]


def test_sciverse_tool_descriptions_distinguish_unique_id_from_doc_id() -> None:
    tools = {tool.name: tool.to_openai_tool()["function"] for tool in build_sciverse_tools()}

    catalog = tools["sciverse_list_catalog"]
    assert "Do not use this to recover from InvalidDocId" in catalog["description"]

    metadata = tools["sciverse_search_papers"]
    assert "unique_id" in metadata["description"]
    assert "not a full-text doc_id" in metadata["description"]
    assert "do not pass unique_id to sciverse_read_content" in metadata["description"]

    semantic = tools["sciverse_semantic_search"]
    assert "doc_id and offset" in semantic["description"]
    assert "When metadata results only contain unique_id" in semantic["description"]

    content = tools["sciverse_read_content"]
    assert "Do not pass metadata unique_id" in content["description"]
    assert "requires doc_id" in content["parameters"]["properties"]["doc_id"]["description"]
