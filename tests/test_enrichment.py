from __future__ import annotations

import json
from typing import Any

from src.harness.config import Settings
from src.harness.enrichment import _s2_id, enrich_citations
from src.harness.schemas import PaperRef


def _settings(**over):
    base = dict(
        intern_api_base="x", intern_api_endpoint="/api/v1/chat/completions", intern_api_key=None,
        intern_model="m", intern_timeout=60, intern_thinking_mode=False, intern_max_retries=3,
        output_dir=None, log_dir=None,
    )
    base.update(over)
    return Settings(**base)


class FakeResponse:
    def __init__(self, status_code: int, payload: Any) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self) -> Any:
        return self._payload


class FakeSession:
    def __init__(self, response: FakeResponse) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def post(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"url": url, **kwargs})
        return self.response


def test_s2_id_prefers_arxiv_then_doi() -> None:
    assert _s2_id(PaperRef(paper_id="p", arxiv_id="2401.12345v2")) == "ARXIV:2401.12345"  # version stripped
    assert _s2_id(PaperRef(paper_id="p", doi="10.1/x")) == "DOI:10.1/x"
    assert _s2_id(PaperRef(paper_id="p")) is None


def test_enrich_sets_citation_counts_aligned_and_leaves_unmatched_none() -> None:
    papers = [
        PaperRef(paper_id="a", arxiv_id="2401.1"),
        PaperRef(paper_id="b", doi="10.1/x"),
        PaperRef(paper_id="c"),  # no id -> not sent, stays None
    ]
    # response aligns with the 2 papers that had ids; second is null (not found)
    session = FakeSession(FakeResponse(200, [{"citationCount": 123}, None]))
    enrich_citations(papers, settings=_settings(), session=session)

    assert papers[0].citation_count == 123
    assert papers[1].citation_count is None
    assert papers[2].citation_count is None
    call = session.calls[0]
    assert call["url"].endswith("/paper/batch")
    assert call["json"] == {"ids": ["ARXIV:2401.1", "DOI:10.1/x"]}


def test_enrich_fails_open_on_http_error() -> None:
    papers = [PaperRef(paper_id="a", arxiv_id="2401.1")]
    # max_attempts=1 -> no retry/backoff sleeps in the test
    enrich_citations(
        papers, settings=_settings(),
        session=FakeSession(FakeResponse(429, {"error": "rate"})), max_attempts=1,
    )
    assert papers[0].citation_count is None  # never raises, leaves None


def test_enrich_disabled_by_setting() -> None:
    papers = [PaperRef(paper_id="a", arxiv_id="2401.1")]
    session = FakeSession(FakeResponse(200, [{"citationCount": 5}]))
    enrich_citations(papers, settings=_settings(enable_citation_enrichment=False), session=session)
    assert papers[0].citation_count is None
    assert session.calls == []  # no call made when disabled
