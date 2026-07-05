from __future__ import annotations

import os
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import requests

from ..types import ToolSpec


ATOM_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


class ArxivClient:
    def __init__(
        self,
        api_base_url: str | None = None,
        output_dir: Path | str | None = None,
        timeout: int | None = None,
        request_delay_seconds: float | None = None,
        user_agent: str | None = None,
        session: Any | None = None,
    ) -> None:
        self.api_base_url = api_base_url or os.getenv("ARXIV_API_BASE_URL", "https://export.arxiv.org/api/query")
        self.output_dir = Path(output_dir or os.getenv("ARXIV_ARTIFACT_DIR", ".harness/artifacts/arxiv"))
        self.timeout = timeout or int(os.getenv("ARXIV_TIMEOUT_SECONDS", "30"))
        self.request_delay_seconds = (
            float(request_delay_seconds)
            if request_delay_seconds is not None
            else float(os.getenv("ARXIV_REQUEST_DELAY_SECONDS", "3"))
        )
        self.user_agent = user_agent or os.getenv("ARXIV_USER_AGENT", "Survey-Harness/0.1")
        self.session = session or requests.Session()
        self._last_request_at = 0.0

    def search_papers(self, arguments: dict[str, Any]) -> dict[str, Any]:
        query = str(arguments.get("query") or "").strip()
        if not query:
            return _validation_error("query is required.")
        max_results = max(1, min(int(arguments.get("max_results") or 10), 100))
        params = {
            "search_query": _build_search_query(arguments),
            "start": max(0, int(arguments.get("start") or 0)),
            "max_results": max_results,
            "sortBy": arguments.get("sort_by") or "relevance",
            "sortOrder": arguments.get("sort_order") or "descending",
        }
        response = self._safe_get(self.api_base_url, params=params)
        if isinstance(response, dict):
            return response
        if response.status_code >= 400:
            return _http_error(response)
        papers = _filter_papers_by_year(_parse_atom_feed(response.text), arguments)
        return {
            "ok": True,
            "count": len(papers),
            "papers": papers,
            "source": "arxiv",
            "next_tool_hints": ["arxiv_get_paper", "arxiv_download_pdf", "mineru_parse_file"],
        }

    def get_paper(self, arguments: dict[str, Any]) -> dict[str, Any]:
        arxiv_id = _normalize_arxiv_id(str(arguments.get("arxiv_id") or ""))
        if not arxiv_id:
            return _validation_error("arxiv_id is required.")
        response = self._safe_get(self.api_base_url, params={"id_list": arxiv_id, "max_results": 1})
        if isinstance(response, dict):
            return response
        if response.status_code >= 400:
            return _http_error(response)
        papers = _parse_atom_feed(response.text)
        if not papers:
            return {
                "ok": False,
                "error_type": "NotFound",
                "message": f"arXiv paper not found: {arxiv_id}",
                "retryable": False,
            }
        return {"ok": True, "paper": papers[0], "next_tool_hints": ["arxiv_download_pdf", "mineru_parse_file"]}

    def download_pdf(self, arguments: dict[str, Any]) -> dict[str, Any]:
        arxiv_id = _normalize_arxiv_id(str(arguments.get("arxiv_id") or ""))
        pdf_url = arguments.get("pdf_url") or (f"https://arxiv.org/pdf/{arxiv_id}" if arxiv_id else "")
        if not pdf_url:
            return _validation_error("arxiv_id or pdf_url is required.")

        response = self._safe_get(str(pdf_url), params=None)
        if isinstance(response, dict):
            return response
        if response.status_code >= 400:
            return _http_error(response)

        self.output_dir.mkdir(parents=True, exist_ok=True)
        filename = _safe_pdf_filename(arguments.get("filename") or arxiv_id or "arxiv-paper")
        path = self.output_dir / filename
        path.write_bytes(response.content)
        return {
            "ok": True,
            "pdf_path": str(path),
            "bytes": len(response.content),
            "mime_type": response.headers.get("content-type", "application/pdf").split(";")[0],
            "next_tool_hint": "mineru_parse_file",
            "mineru_arguments": {"file_path": str(path)},
        }

    def _get(self, url: str, params: dict[str, Any] | None) -> Any:
        self._respect_rate_limit()
        return self.session.get(
            url,
            headers={"User-Agent": self.user_agent},
            params={key: value for key, value in (params or {}).items() if value is not None},
            timeout=self.timeout,
        )

    def _safe_get(self, url: str, params: dict[str, Any] | None) -> Any:
        try:
            return self._get(url, params=params)
        except requests.Timeout as exc:
            return {
                "ok": False,
                "error_type": "Timeout",
                "message": f"arXiv request timed out: {exc}",
                "retryable": True,
            }
        except requests.RequestException as exc:
            return {
                "ok": False,
                "error_type": exc.__class__.__name__,
                "message": f"arXiv request failed: {exc}",
                "retryable": True,
            }

    def _respect_rate_limit(self) -> None:
        if self.request_delay_seconds <= 0:
            return
        elapsed = time.monotonic() - self._last_request_at
        if self._last_request_at and elapsed < self.request_delay_seconds:
            time.sleep(self.request_delay_seconds - elapsed)
        self._last_request_at = time.monotonic()


def build_arxiv_tools(client: ArxivClient | None = None) -> list[ToolSpec]:
    client = client or ArxivClient()
    return [
        ToolSpec(
            name="arxiv_search_papers",
            description=(
                "Search arXiv for recent preprints and new leads that Sciverse may not cover yet. "
                "Use for query expansion, fresh papers, arXiv categories, or when Sciverse metadata/semantic "
                "search suggests a topic but lacks preprint coverage. Results include abstracts and PDF URLs."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Short arXiv search query; prefer focused keywords."},
                    "categories": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "arXiv categories such as cs.CL, cs.AI, stat.ML, or cs.LG.",
                    },
                    "year_from": {"type": "integer", "description": "Earliest submitted year."},
                    "year_to": {"type": "integer", "description": "Latest submitted year."},
                    "start": {"type": "integer", "minimum": 0, "default": 0},
                    "max_results": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "default": 10,
                        "description": "Use 10-50 for survey recall; keep smaller for exploration.",
                    },
                    "sort_by": {
                        "type": "string",
                        "enum": ["relevance", "lastUpdatedDate", "submittedDate"],
                        "default": "relevance",
                    },
                    "sort_order": {"type": "string", "enum": ["ascending", "descending"], "default": "descending"},
                },
                "required": ["query"],
            },
            handler=client.search_papers,
            group="retrieval",
            stage_tags=("retrieve",),
        ),
        ToolSpec(
            name="arxiv_get_paper",
            description="Get structured metadata for a known arXiv id before downloading or citing it.",
            parameters={
                "type": "object",
                "properties": {"arxiv_id": {"type": "string", "description": "arXiv id, with or without version."}},
                "required": ["arxiv_id"],
            },
            handler=client.get_paper,
            group="retrieval",
            stage_tags=("retrieve", "extract"),
        ),
        ToolSpec(
            name="arxiv_download_pdf",
            description=(
                "Download an arXiv PDF to a local artifact path so MinerU can parse it when Sciverse lacks full text "
                "or when a newly discovered arXiv paper needs PDF-level evidence extraction."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "arxiv_id": {"type": "string", "description": "arXiv id, with or without version."},
                    "pdf_url": {"type": "string", "description": "Direct PDF URL from arXiv search results."},
                    "filename": {"type": "string", "description": "Optional local PDF filename."},
                },
            },
            handler=client.download_pdf,
            group="retrieval",
            stage_tags=("parse", "extract"),
        ),
    ]


def _build_search_query(arguments: dict[str, Any]) -> str:
    query = str(arguments.get("query") or "").strip()
    parts = [f"all:{query}"]
    categories = _normalize_categories(arguments.get("categories"))
    if categories:
        parts.append("(" + " OR ".join(f"cat:{category}" for category in categories) + ")")
    return " AND ".join(parts)


def _filter_papers_by_year(papers: list[dict[str, Any]], arguments: dict[str, Any]) -> list[dict[str, Any]]:
    year_from = int(arguments["year_from"]) if arguments.get("year_from") else None
    year_to = int(arguments["year_to"]) if arguments.get("year_to") else None
    if year_from is None and year_to is None:
        return papers
    filtered = []
    for paper in papers:
        year = _published_year(paper)
        if year is None:
            filtered.append(paper)
            continue
        if year_from is not None and year < year_from:
            continue
        if year_to is not None and year > year_to:
            continue
        filtered.append(paper)
    return filtered


def _normalize_categories(value: Any) -> list[str]:
    if not value:
        return []
    if isinstance(value, str):
        value = value.strip().strip("[]")
        candidates = re.split(r"[\s,]+", value)
    else:
        candidates = value
    categories = []
    for category in candidates:
        cleaned = str(category).strip().strip("'\"")
        if cleaned:
            categories.append(cleaned)
    return categories


def _published_year(paper: dict[str, Any]) -> int | None:
    value = str(paper.get("published") or paper.get("updated") or "")
    match = re.match(r"(\d{4})", value)
    return int(match.group(1)) if match else None


def _parse_atom_feed(text: str) -> list[dict[str, Any]]:
    root = ET.fromstring(text)
    papers = []
    for entry in root.findall("atom:entry", ATOM_NS):
        paper = {
            "arxiv_id": _normalize_arxiv_id(_text(entry, "atom:id")),
            "title": _clean(_text(entry, "atom:title")),
            "summary": _clean(_text(entry, "atom:summary")),
            "authors": [_clean(author.findtext("atom:name", default="", namespaces=ATOM_NS)) for author in entry.findall("atom:author", ATOM_NS)],
            "published": _text(entry, "atom:published"),
            "updated": _text(entry, "atom:updated"),
            "doi": _text(entry, "arxiv:doi") or None,
            "journal_ref": _text(entry, "arxiv:journal_ref") or None,
            "comment": _text(entry, "arxiv:comment") or None,
            "primary_category": _primary_category(entry),
            "categories": [category.attrib.get("term", "") for category in entry.findall("atom:category", ATOM_NS) if category.attrib.get("term")],
            "abs_url": "",
            "pdf_url": "",
            "source": "arxiv",
        }
        for link in entry.findall("atom:link", ATOM_NS):
            href = (link.attrib.get("href") or "").replace("http://", "https://")
            if link.attrib.get("type") == "application/pdf" or link.attrib.get("title") == "pdf":
                paper["pdf_url"] = href
            elif link.attrib.get("rel") == "alternate":
                paper["abs_url"] = href
        if not paper["pdf_url"] and paper["arxiv_id"]:
            paper["pdf_url"] = f"https://arxiv.org/pdf/{paper['arxiv_id']}"
        papers.append(paper)
    return papers


def _text(entry: ET.Element, path: str) -> str:
    return entry.findtext(path, default="", namespaces=ATOM_NS).strip()


def _primary_category(entry: ET.Element) -> str:
    node = entry.find("arxiv:primary_category", ATOM_NS)
    return (node.attrib.get("term", "") if node is not None else "").strip()


def _normalize_arxiv_id(value: str) -> str:
    value = value.strip()
    value = re.sub(r"^https?://arxiv\.org/(abs|pdf)/", "", value)
    value = re.sub(r"\.pdf$", "", value)
    return value


def _safe_pdf_filename(value: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value)).strip(".-")
    if not name:
        name = "arxiv-paper"
    if not name.lower().endswith(".pdf"):
        name += ".pdf"
    return name


def _clean(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _validation_error(message: str) -> dict[str, Any]:
    return {"ok": False, "error_type": "ValidationError", "message": message, "retryable": False}


def _http_error(response: Any) -> dict[str, Any]:
    return {
        "ok": False,
        "error_type": "HTTPError",
        "message": f"arXiv API HTTP {response.status_code}: {response.text}",
        "retryable": response.status_code in {429, 500, 502, 503, 504},
    }
