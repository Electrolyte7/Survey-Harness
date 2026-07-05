from __future__ import annotations

from typing import Any

import requests

from src.harness.schemas import Evidence, PaperRef
from src.harness.skills.adapters.arxiv import ArxivClient
from src.harness.sources import ArxivSource, CompositeSource

_ATOM = """<?xml version="1.0"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2401.12345v2</id>
    <title>A Great World Model</title>
    <summary>We propose a world model that predicts environment dynamics.</summary>
    <author><name>Jane Doe</name></author>
    <author><name>John Roe</name></author>
    <published>2024-01-20T00:00:00Z</published>
    <updated>2024-02-01T00:00:00Z</updated>
    <arxiv:doi>10.1234/xyz</arxiv:doi>
    <arxiv:journal_ref>NeurIPS 2024</arxiv:journal_ref>
    <arxiv:primary_category term="cs.LG"/>
    <category term="cs.LG"/>
    <link rel="alternate" href="http://arxiv.org/abs/2401.12345v2"/>
    <link title="pdf" type="application/pdf" href="http://arxiv.org/pdf/2401.12345v2"/>
  </entry>
</feed>"""


class FakeResponse:
    def __init__(self, status_code: int, text: str) -> None:
        self.status_code = status_code
        self.text = text
        self.content = text.encode()
        self.headers = {"content-type": "application/atom+xml"}


class FakeSession:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls: list[dict[str, Any]] = []

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"url": url, **kwargs})
        return FakeResponse(200, self.text)


def _arxiv_source(text: str = _ATOM) -> ArxivSource:
    client = ArxivClient(session=FakeSession(text), request_delay_seconds=0)
    return ArxivSource(client)


def test_arxiv_source_maps_fields() -> None:
    refs = _arxiv_source().search_papers(["world models"], limit=10)
    assert len(refs) == 1
    r = refs[0]
    assert r.source == "arxiv"
    assert r.arxiv_id == "2401.12345v2"
    assert r.title == "A Great World Model"
    assert r.authors == ["Jane Doe", "John Roe"]
    assert r.year == 2024
    assert r.published_date.startswith("2024-01-20")
    assert r.venue == "NeurIPS 2024"  # journal_ref preferred over bare "arXiv"
    assert r.doi == "10.1234/xyz"
    assert r.url == "https://arxiv.org/abs/2401.12345v2"
    assert "world model" in r.abstract
    assert r.paper_id.startswith("doe2024-")


def test_arxiv_source_evidence_is_abstract_only() -> None:
    refs = _arxiv_source().search_papers(["world models"], limit=10)
    evidence = _arxiv_source().evidence_for_paper(refs[0], top_k=6)
    assert len(evidence) == 1
    assert evidence[0].source_kind == "abstract"
    assert evidence[0].evidence_id == f"{refs[0].paper_id}#0"


class FakeMinerU:
    def __init__(self, result: dict) -> None:
        self.result = result
        self.calls: list[dict] = []

    def parse_url(self, arguments: dict) -> dict:
        self.calls.append(arguments)
        return self.result


def test_arxiv_source_fulltext_adds_evidence_chunks() -> None:
    md = (
        "# Introduction\n\n"
        + ("This paper studies world models and proposes a latent dynamics approach. " * 8)
        + "\n\n## Method\n\n"
        + ("The architecture encodes observations into a compact latent state and rolls out futures. " * 8)
        + "\n\n## Results\n\n"
        + ("We report strong results across 40 continuous control benchmarks with a single agent. " * 8)
    )
    mineru = FakeMinerU({"ok": True, "markdown": md})
    src = ArxivSource(
        ArxivClient(session=FakeSession(_ATOM), request_delay_seconds=0),
        mineru_client=mineru, fulltext=True,
    )
    ref = src.search_papers(["world models"], limit=10)[0]
    evidence = src.evidence_for_paper(ref, top_k=3)

    assert mineru.calls and mineru.calls[0]["url"].endswith(ref.arxiv_id)
    assert len(evidence) > 1  # abstract + full-text chunks
    assert evidence[0].source_kind == "abstract"
    assert any(e.source_kind == "main" for e in evidence)  # full-text chunk present
    assert all(e.evidence_id == f"{ref.paper_id}#{i}" for i, e in enumerate(evidence))


def test_arxiv_source_fulltext_falls_back_to_abstract_on_mineru_failure() -> None:
    mineru = FakeMinerU({"ok": False, "error_type": "Timeout", "message": "slow"})
    src = ArxivSource(
        ArxivClient(session=FakeSession(_ATOM), request_delay_seconds=0),
        mineru_client=mineru, fulltext=True,
    )
    ref = src.search_papers(["world models"], limit=10)[0]
    evidence = src.evidence_for_paper(ref, top_k=3)
    assert len(evidence) == 1 and evidence[0].source_kind == "abstract"


def test_arxiv_source_merges_matched_queries_across_queries() -> None:
    refs = _arxiv_source().search_papers(["world models", "latent dynamics"], limit=10)
    assert len(refs) == 1  # same arxiv_id across both queries -> deduped
    assert refs[0].matched_queries == ["world models", "latent dynamics"]
    assert refs[0].score == 2.0


# --- CompositeSource --------------------------------------------------------


class StubSource:
    def __init__(self, name: str, refs: list[PaperRef]) -> None:
        self.SOURCE_NAME = name
        self._refs = refs
        self.evidence_calls: list[str] = []

    def search_papers(self, queries, limit):
        return list(self._refs)

    def evidence_for_paper(self, paper, top_k):
        self.evidence_calls.append(paper.paper_id)
        return [Evidence(evidence_id=f"{paper.paper_id}#0", paper_id=paper.paper_id, evidence_text="x")]


def test_composite_concatenates_sciverse_first() -> None:
    sci = StubSource("sciverse", [PaperRef(paper_id="s1", source="sciverse")])
    arx = StubSource("arxiv", [PaperRef(paper_id="a1", source="arxiv")])
    comp = CompositeSource([sci, arx])
    refs = comp.search_papers(["q"], 10)
    assert [r.paper_id for r in refs] == ["s1", "a1"]  # sciverse first


def test_composite_continues_when_one_search_source_times_out(caplog) -> None:
    class FailingSource:
        SOURCE_NAME = "arxiv"

        def search_papers(self, queries, limit):
            raise requests.ReadTimeout("arxiv timed out")

    sci = StubSource("sciverse", [PaperRef(paper_id="s1", source="sciverse")])
    comp = CompositeSource([FailingSource(), sci])

    refs = comp.search_papers(["q"], 10)

    assert [r.paper_id for r in refs] == ["s1"]
    assert "search failed" in caplog.text


def test_composite_routes_evidence_by_source() -> None:
    sci = StubSource("sciverse", [])
    arx = StubSource("arxiv", [])
    comp = CompositeSource([sci, arx])
    comp.evidence_for_paper(PaperRef(paper_id="a1", source="arxiv", abstract="x"), top_k=6)
    assert arx.evidence_calls == ["a1"] and sci.evidence_calls == []
