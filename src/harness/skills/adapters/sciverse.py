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
        timeout: int | None = None,
        session: Any | None = None,
    ) -> None:
        self.base_url = (base_url or os.getenv("SCIVERSE_API_BASE_URL") or "https://api.sciverse.space").rstrip("/")
        self.token = token or os.getenv("SCIVERSE_API_TOKEN")
        self.timeout = timeout or int(os.getenv("SCIVERSE_TIMEOUT_SECONDS", "30"))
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
            description=(
                "List available Sciverse metadata fields, searchable fields, filter operators, and sample values. "
                "Use before complex metadata filtering when the exact field name or operator is uncertain. "
                "Do not use this to recover from InvalidDocId; follow the error's recommended_next_tool instead."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "include_sample_values": {
                        "type": "boolean",
                        "description": "Whether to include sample field values for planning filters.",
                    }
                },
            },
            handler=client.list_catalog,
        ),
        ToolSpec(
            name="sciverse_search_papers",
            description=(
                "Run metadata-first literature search over paper records for broad survey recall, title/abstract "
                "discovery, DOI/year/venue filtering, and candidate pool construction. Use this together with "
                "sciverse_semantic_search: first broaden candidate papers with metadata, then retrieve evidence "
                "chunks semantically. Metadata results may include unique_id for record identity; unique_id is "
                "not a full-text doc_id, so do not pass unique_id to sciverse_read_content unless a separate doc_id "
                "field is explicitly present. For survey work, prefer page_size around 50 and vary query wording."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Metadata query over title, abstract, keywords, or topic phrases.",
                    },
                    "authors": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Author names to filter or bias toward.",
                    },
                    "year_from": {"type": "integer", "description": "Earliest publication year to include."},
                    "year_to": {"type": "integer", "description": "Latest publication year to include."},
                    "publication_types": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Publication types such as article, review, conference, preprint, or book chapter.",
                    },
                    "venues": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Journal, conference, or venue names to include.",
                    },
                    "fields_of_study": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Research areas or disciplines for filtering or broadening search.",
                    },
                    "keywords": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Topic keywords, synonyms, abbreviations, or method names.",
                    },
                    "doi": {"type": "string", "description": "DOI lookup when a specific paper is known."},
                    "open_access": {
                        "type": "boolean",
                        "description": "Prefer or require open-access records when supported by the API.",
                    },
                    "filters_advanced": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "Raw Sciverse advanced filter objects from sciverse_list_catalog.",
                    },
                    "sort_by": {
                        "type": "string",
                        "enum": ["relevance", "year", "citation_count"],
                        "description": "Preferred result ordering when supported by the API.",
                    },
                    "page": {"type": "integer", "minimum": 1, "description": "Page number for paging through results."},
                    "page_size": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "default": 50,
                        "description": "Number of metadata records to return. Use 30-100 for survey recall.",
                    },
                },
            },
            handler=client.search_papers,
        ),
        ToolSpec(
            name="sciverse_semantic_search",
            description=(
                "Search scientific literature chunks semantically for RAG evidence, survey synthesis, and passage-level "
                "support. For broad literature reviews, use query expansion: issue several focused queries with synonyms, "
                "methods, applications, and review/survey phrasing; set top_k to 20-50; deduplicate by doc_id; then call "
                "sciverse_read_content on promising doc_id and offset values. When metadata results only contain unique_id, "
                "run semantic search with title/topic phrases to obtain full-text doc_id and offset before reading content."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 2048,
                        "description": (
                            "Focused semantic query. For surveys, run multiple rewritten queries rather than relying "
                            "on one broad sentence."
                        ),
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 50,
                        "default": 20,
                        "description": "Number of chunks to retrieve. Use 20-50 for survey recall, lower values for quick checks.",
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["fast", "balanced", "quality"],
                        "default": "quality",
                        "description": "Retrieval mode. Use quality for final evidence collection, fast for exploration.",
                    },
                },
                "required": ["query"],
            },
            handler=client.semantic_search,
        ),
        ToolSpec(
            name="sciverse_read_content",
            description=(
                "Read a Markdown content slice for a Sciverse doc_id and byte offset after search hits. "
                "Use this to expand promising semantic chunks into surrounding context, methods, results, "
                "tables, figure references, and citation-worthy evidence. Do not pass metadata unique_id here; "
                "use only a full-text doc_id returned by semantic search or an explicit doc_id field."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "doc_id": {
                        "type": "string",
                        "description": "Full-text document id returned by semantic search hits; requires doc_id, not metadata unique_id.",
                    },
                    "offset": {
                        "type": "integer",
                        "description": "Byte or content offset returned by a search hit; use 0 to start at the beginning.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum content slice size. Increase when evidence needs surrounding context.",
                    },
                },
                "required": ["doc_id"],
            },
            handler=client.read_content,
        ),
        ToolSpec(
            name="sciverse_get_resource",
            description=(
                "Fetch a figure, table, or other resource referenced by Sciverse Markdown. Use only after "
                "sciverse_read_content reveals an explicit resource file name that is useful for analysis."
            ),
            parameters={
                "type": "object",
                "properties": {"file_name": {"type": "string", "description": "Resource file name from Sciverse Markdown."}},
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
