from __future__ import annotations

import json
from typing import Any

from src.harness.schemas import PaperRef
from src.harness.skills.adapters.sciverse import SciverseClient
from src.harness.sources import FixtureSource, SciverseSource, make_paper_id


class FakeResponse:
    def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload)
        self.headers = {"content-type": "application/json"}

    def json(self) -> dict[str, Any]:
        return self._payload


class RoutedSession:
    """Return a canned payload chosen by which endpoint the URL hits."""

    def __init__(self, routes: dict[str, dict[str, Any]]) -> None:
        self.routes = routes
        self.calls: list[dict[str, Any]] = []

    def _match(self, url: str) -> FakeResponse:
        for key, payload in self.routes.items():
            if key in url:
                return FakeResponse(200, payload)
        return FakeResponse(404, {"error": "no route"})

    def post(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"method": "POST", "url": url, **kwargs})
        return self._match(url)

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"method": "GET", "url": url, **kwargs})
        return self._match(url)


# --- fixture source --------------------------------------------------------


def test_fixture_source_search_and_evidence_have_provenance() -> None:
    src = FixtureSource()
    refs = src.search_papers(["world models"], limit=30)
    assert len(refs) >= 5
    paper = next(r for r in refs if r.paper_id == "ha2018-world-models")
    assert "world models" in paper.matched_queries

    evidence = src.evidence_for_paper(paper, top_k=6)
    assert evidence, "fixture paper should have evidence"
    assert all(e.paper_id == "ha2018-world-models" for e in evidence)
    assert all(e.evidence_id.startswith("ha2018-world-models#") for e in evidence)
    assert {e.claim_type for e in evidence} & {"problem", "method", "architecture"}


# --- paper id --------------------------------------------------------------


def test_make_paper_id_is_stable_slug() -> None:
    assert make_paper_id(["David Ha", "Jürgen Schmidhuber"], 2018, "World Models") == "ha2018-world-models"
    assert make_paper_id([], None, "") .startswith("paper")


# --- live Sciverse source --------------------------------------------------


def _sciverse_source(routes: dict[str, dict[str, Any]]) -> tuple[SciverseSource, RoutedSession]:
    session = RoutedSession(routes)
    client = SciverseClient(base_url="https://api.sciverse.space", token="tok", session=session)
    return SciverseSource(client), session


def test_sciverse_search_maps_metadata_and_dedupes_across_queries() -> None:
    results = {
        "results": [
            {
                "unique_id": "u1",
                "doc_id": "d1",
                "title": "World Models",
                "author": [{"name": "David Ha"}, {"name": "Jürgen Schmidhuber"}],
                "abstract": "A compressed spatial and temporal model.",
                "publication_venue_name_unified": "NeurIPS",
                "publication_published_year": 2018,
                "doi": "10.x/y",
            }
        ]
    }
    source, session = _sciverse_source({"meta-search": results})
    refs = source.search_papers(["world models", "latent dynamics"], limit=10)

    assert len(refs) == 1  # same doc across both queries -> deduped
    ref = refs[0]
    assert ref.title == "World Models" and ref.year == 2018 and ref.venue == "NeurIPS"
    assert ref.authors == ["David Ha", "Jürgen Schmidhuber"]
    assert ref.doc_id == "d1" and ref.url == "https://doi.org/10.x/y"
    assert ref.matched_queries == ["world models", "latent dynamics"]
    assert session.calls[0]["url"] == "https://api.sciverse.space/meta-search"


def test_sciverse_search_dedupes_same_title_across_distinct_dois() -> None:
    results = {
        "results": [
            {
                "unique_id": "u1",
                "doc_id": "",
                "title": "World Action Models: A Survey",
                "author": [{"name": "Qiuhong Shen"}],
                "publication_published_year": 2026,
                "doi": "10.48550/arxiv.2606.20781",
            },
            {
                "unique_id": "u2",
                "doc_id": "",
                "title": "World Action Models: A Survey",
                "author": [{"name": "Qiuhong Shen"}],
                "publication_published_year": 2026,
                "doi": "10.20944/preprints202606.1403.v1",
            },
        ]
    }
    source, _ = _sciverse_source({"meta-search": results})

    refs = source.search_papers(["world models"], limit=10)

    assert len(refs) == 1
    assert refs[0].title == "World Action Models: A Survey"


def test_sciverse_evidence_filters_hits_by_doc_id() -> None:
    routes = {
        "content": {"text": "Full text opening about the environment model.", "more": False},
        "agentic-search": {
            "hits": [
                {"doc_id": "d1", "chunk_id": "c1", "chunk": "Our method learns latent dynamics.", "score": 0.8, "offset": 10, "page_no": 2},
                {"doc_id": "OTHER", "chunk_id": "c9", "chunk": "Unrelated paper chunk.", "score": 0.7, "offset": 5},
            ]
        },
    }
    source, _ = _sciverse_source(routes)
    paper = PaperRef(paper_id="ha2018-world-models", title="World Models", doc_id="d1", abstract="An abstract.")

    evidence = source.evidence_for_paper(paper, top_k=5)

    texts = [e.evidence_text for e in evidence]
    assert "An abstract." in texts  # abstract always included as evidence
    assert any("latent dynamics" in t for t in texts)  # same-doc chunk kept
    assert all("Unrelated paper chunk." not in t for t in texts)  # other-doc chunk dropped
    assert all(e.paper_id == "ha2018-world-models" for e in evidence)
    # a same-doc chunk carries provenance
    chunk_ev = next(e for e in evidence if "latent dynamics" in e.evidence_text)
    assert chunk_ev.offset == 10 and chunk_ev.page == 2 and chunk_ev.chunk_id == "c1"


def test_sciverse_evidence_abstract_only_without_doc_id() -> None:
    source, session = _sciverse_source({})
    paper = PaperRef(paper_id="p1", title="No Full Text", doc_id="", abstract="Only an abstract here.")
    evidence = source.evidence_for_paper(paper, top_k=5)
    assert len(evidence) == 1 and evidence[0].source_kind == "abstract"
    # no doc_id -> no content/semantic calls at all
    assert session.calls == []
