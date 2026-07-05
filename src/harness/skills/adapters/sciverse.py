from __future__ import annotations

import os
from typing import Any

import requests

from ..types import ToolSpec


class SciverseClient:
    def __init__(
        self,
        base_url: str | None = None,
        token: str | None = None,
        timeout: int = 30,
        session: Any | None = None,
    ) -> None:
        self.base_url = (base_url or os.getenv("SCIVERSE_API_BASE_URL") or "https://api.sciverse.space").rstrip("/")
        self.token = token or os.getenv("SCIVERSE_API_TOKEN")
        self.timeout = timeout
        self.session = session or requests.Session()

    def list_catalog(self, arguments: dict[str, Any]) -> dict[str, Any]:
        return self._get("meta-catalog", arguments)

    def search_papers(self, arguments: dict[str, Any]) -> dict[str, Any]:
        return self._post("meta-search", arguments)

    def semantic_search(self, arguments: dict[str, Any]) -> dict[str, Any]:
        return self._post("agentic-search", arguments)

    def read_content(self, arguments: dict[str, Any]) -> dict[str, Any]:
        doc_id = str(arguments.get("doc_id") or "")
        if _looks_like_metadata_unique_id(doc_id):
            lookup_hint = _metadata_lookup_hint(doc_id)
            return {
                "ok": False,
                "error_type": "InvalidDocId",
                "message": (
                    "The provided doc_id looks like a metadata unique_id, not a full-text doc_id. "
                    "Do not pass unique_id to sciverse_read_content. Next call should be "
                    "sciverse_semantic_search with the paper title, topic, or DOI to obtain a full-text "
                    "doc_id and offset first."
                ),
                "invalid_identifier": doc_id,
                "invalid_identifier_type": "metadata_unique_id",
                "recommended_next_tool": "sciverse_semantic_search",
                "recommended_arguments": {
                    "query": lookup_hint,
                    "top_k": 20,
                    "mode": "quality",
                },
                "retryable": False,
            }
        return self._get("content", arguments)

    def get_resource(self, arguments: dict[str, Any]) -> dict[str, Any]:
        return self._get("resource", arguments)

    def _post(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.token:
            return {
                "ok": False,
                "error_type": "AuthError",
                "message": "SCIVERSE_API_TOKEN is not configured.",
                "retryable": False,
            }
        response = self.session.post(
            f"{self.base_url}/{endpoint}",
            headers={"Authorization": f"Bearer {self.token}"},
            json=payload,
            timeout=self.timeout,
        )
        if response.status_code >= 400:
            return _error_from_response(response)
        data = response.json()
        if isinstance(data, dict):
            return {"ok": True, **data}
        return {"ok": True, "data": data}

    def _get(self, endpoint: str, params: dict[str, Any]) -> dict[str, Any]:
        if not self.token:
            return {
                "ok": False,
                "error_type": "AuthError",
                "message": "SCIVERSE_API_TOKEN is not configured.",
                "retryable": False,
            }
        response = self.session.get(
            f"{self.base_url}/{endpoint}",
            headers={"Authorization": f"Bearer {self.token}"},
            params={key: value for key, value in params.items() if value is not None},
            timeout=self.timeout,
        )
        if response.status_code >= 400:
            return _error_from_response(response)
        if endpoint == "resource":
            return {
                "ok": True,
                "bytes": response.content,
                "mime_type": response.headers.get("content-type", "application/octet-stream").split(";")[0],
            }
        data = response.json()
        if isinstance(data, dict):
            return {"ok": True, **data}
        return {"ok": True, "data": data}


def build_sciverse_tools(client: SciverseClient | None = None) -> list[ToolSpec]:
    client = client or SciverseClient()
    return [
        ToolSpec(
            name="sciverse_list_catalog",
            description="List available Sciverse metadata fields and filter operators.",
            parameters={
                "type": "object",
                "properties": {"include_sample_values": {"type": "boolean"}},
            },
            handler=client.list_catalog,
        ),
        ToolSpec(
            name="sciverse_search_papers",
            description="Search papers by structured metadata such as query, authors, year, and filters.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "authors": {"type": "array", "items": {"type": "string"}},
                    "year_from": {"type": "integer"},
                    "filters_advanced": {"type": "array", "items": {"type": "object"}},
                    "page_size": {"type": "integer", "minimum": 1, "maximum": 100},
                },
            },
            handler=client.search_papers,
        ),
        ToolSpec(
            name="sciverse_semantic_search",
            description="Search scientific literature chunks semantically for RAG evidence.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "minLength": 1, "maxLength": 2048},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 50},
                    "mode": {"type": "string", "enum": ["fast", "balanced", "quality"]},
                },
                "required": ["query"],
            },
            handler=client.semantic_search,
        ),
        ToolSpec(
            name="sciverse_read_content",
            description="Read a Markdown content slice for a Sciverse doc_id and byte offset.",
            parameters={
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["doc_id"],
            },
            handler=client.read_content,
        ),
        ToolSpec(
            name="sciverse_get_resource",
            description="Fetch a figure or table resource referenced by Sciverse Markdown.",
            parameters={
                "type": "object",
                "properties": {"file_name": {"type": "string"}},
                "required": ["file_name"],
            },
            handler=client.get_resource,
        ),
    ]


def _error_from_response(response: Any) -> dict[str, Any]:
    retryable = response.status_code in {429, 502, 503}
    error_type = {
        400: "ValidationError",
        401: "AuthError",
        403: "AuthError",
        429: "RateLimitError",
        502: "ServiceUnavailable",
        503: "ServiceUnavailable",
    }.get(response.status_code, "HTTPError")
    return {
        "ok": False,
        "error_type": error_type,
        "message": f"Sciverse API HTTP {response.status_code}: {response.text}",
        "retryable": retryable,
    }


def _looks_like_metadata_unique_id(value: str) -> bool:
    return value.startswith(("paper:", "ebook:"))


def _metadata_lookup_hint(value: str) -> str:
    for prefix in ("paper:", "ebook:"):
        if value.startswith(prefix):
            return value[len(prefix) :]
    return value
