from __future__ import annotations

from pathlib import Path
from typing import Any

import requests

from src.harness.skills.adapters.arxiv import ArxivClient, build_arxiv_tools


ATOM_RESPONSE = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2401.12345v2</id>
    <updated>2024-02-01T00:00:00Z</updated>
    <published>2024-01-01T00:00:00Z</published>
    <title> Retrieval Augmented Literature Review Agents </title>
    <summary> We study LLM agents for literature reviews. </summary>
    <author><name>Alice Smith</name></author>
    <author><name>Bob Lee</name></author>
    <arxiv:doi>10.48550/arXiv.2401.12345</arxiv:doi>
    <category term="cs.CL" />
    <category term="cs.AI" />
    <link href="http://arxiv.org/abs/2401.12345v2" rel="alternate" type="text/html" />
    <link title="pdf" href="http://arxiv.org/pdf/2401.12345v2" rel="related" type="application/pdf" />
  </entry>
</feed>
"""


class FakeResponse:
    def __init__(self, status_code: int, text: str = "", content: bytes = b"") -> None:
        self.status_code = status_code
        self.text = text
        self.content = content or text.encode("utf-8")
        self.headers = {"content-type": "application/pdf"}


class FakeSession:
    def __init__(self, responses: list[FakeResponse]) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"url": url, **kwargs})
        return self.responses.pop(0)


def test_arxiv_search_papers_queries_official_api_and_parses_entries() -> None:
    session = FakeSession([FakeResponse(200, ATOM_RESPONSE)])
    client = ArxivClient(session=session, request_delay_seconds=0)

    result = client.search_papers(
        {
            "query": "LLM agents literature review",
            "categories": ["cs.CL", "cs.AI"],
            "year_from": 2024,
            "max_results": 5,
            "sort_by": "submittedDate",
        }
    )

    assert result["ok"] is True
    assert result["count"] == 1
    paper = result["papers"][0]
    assert paper["arxiv_id"] == "2401.12345v2"
    assert paper["title"] == "Retrieval Augmented Literature Review Agents"
    assert paper["authors"] == ["Alice Smith", "Bob Lee"]
    assert paper["categories"] == ["cs.CL", "cs.AI"]
    assert paper["pdf_url"] == "https://arxiv.org/pdf/2401.12345v2"
    call = session.calls[0]
    assert call["url"] == "https://export.arxiv.org/api/query"
    assert call["params"]["max_results"] == 5
    assert "cat:cs.CL" in call["params"]["search_query"]
    assert "submittedDate" not in call["params"]["search_query"]


def test_arxiv_search_papers_accepts_stringified_categories() -> None:
    session = FakeSession([FakeResponse(200, ATOM_RESPONSE)])
    client = ArxivClient(session=session, request_delay_seconds=0)

    result = client.search_papers(
        {
            "query": "LLM agents",
            "categories": "[cs.CL, cs.AI]",
            "max_results": 5,
        }
    )

    assert result["ok"] is True
    search_query = session.calls[0]["params"]["search_query"]
    assert "cat:cs.CL" in search_query
    assert "cat:cs.AI" in search_query


def test_arxiv_get_paper_fetches_by_id() -> None:
    session = FakeSession([FakeResponse(200, ATOM_RESPONSE)])
    client = ArxivClient(session=session, request_delay_seconds=0)

    result = client.get_paper({"arxiv_id": "2401.12345"})

    assert result["ok"] is True
    assert result["paper"]["arxiv_id"] == "2401.12345v2"
    assert session.calls[0]["params"]["id_list"] == "2401.12345"


def test_arxiv_download_pdf_saves_file_for_mineru(tmp_path: Path) -> None:
    session = FakeSession([FakeResponse(200, content=b"%PDF-1.4 fake")])
    client = ArxivClient(session=session, output_dir=tmp_path, request_delay_seconds=0)

    result = client.download_pdf({"arxiv_id": "2401.12345v2"})

    assert result["ok"] is True
    pdf_path = Path(result["pdf_path"])
    assert pdf_path.read_bytes() == b"%PDF-1.4 fake"
    assert result["next_tool_hint"] == "mineru_parse_file"
    assert session.calls[0]["url"] == "https://arxiv.org/pdf/2401.12345v2"


def test_arxiv_search_papers_returns_retryable_timeout_error() -> None:
    class TimeoutSession:
        def get(self, url: str, **kwargs: Any) -> FakeResponse:
            raise requests.ReadTimeout("too slow")

    client = ArxivClient(session=TimeoutSession(), request_delay_seconds=0)

    result = client.search_papers({"query": "LLM agents", "max_results": 5})

    assert result["ok"] is False
    assert result["error_type"] == "Timeout"
    assert result["retryable"] is True


def test_build_arxiv_tools_registers_search_get_and_download() -> None:
    tools = build_arxiv_tools(ArxivClient(request_delay_seconds=0))

    assert [tool.name for tool in tools] == ["arxiv_search_papers", "arxiv_get_paper", "arxiv_download_pdf"]
    search = tools[0].to_openai_tool()["function"]
    assert "Sciverse" in search["description"]
    assert "new leads" in search["description"]
    download = tools[2].to_openai_tool()["function"]
    assert "MinerU" in download["description"]
