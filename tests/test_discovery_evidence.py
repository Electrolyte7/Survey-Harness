from __future__ import annotations

from src.harness.discovery import discover
from src.harness.evidence import build_evidence_bank
from src.harness.schemas import Discovery, Evidence, PaperRef


class StubSource:
    def __init__(self, refs, evidence_map=None) -> None:
        self.refs = refs
        self.evidence_map = evidence_map or {}
        self.evidence_calls: list[str] = []

    def search_papers(self, queries, limit):
        return list(self.refs)

    def evidence_for_paper(self, paper, top_k):
        self.evidence_calls.append(paper.paper_id)
        return list(self.evidence_map.get(paper.paper_id, []))


def test_discover_dedupes_colliding_ids_and_ranks() -> None:
    refs = [
        PaperRef(paper_id="dup", title="A", year=2020, matched_queries=["q1"]),
        PaperRef(paper_id="dup", title="B", year=2024, matched_queries=["q1", "q2"]),
        PaperRef(paper_id="solo", title="C", year=2019, matched_queries=["q1"]),
    ]
    disc = discover("t", ["q1", "q2"], StubSource(refs), max_papers=10)

    ids = [p.paper_id for p in disc.papers]
    assert len(set(ids)) == 3  # collision suffixed to be unique
    # broadest query-match first, then recency
    assert disc.papers[0].title == "B"


def test_dedupe_ids_avoids_collision_with_preexisting_suffix() -> None:
    # ['p','p','p-2']: naive suffixing would make the 2nd 'p-2' collide with the 3rd.
    refs = [PaperRef(paper_id="p"), PaperRef(paper_id="p"), PaperRef(paper_id="p-2")]
    disc = discover("t", ["q"], StubSource(refs), max_papers=10)
    ids = [p.paper_id for p in disc.papers]
    assert len(ids) == len(set(ids)), ids


def test_discover_caps_papers() -> None:
    refs = [PaperRef(paper_id=f"p{i}", year=2000 + i) for i in range(10)]
    disc = discover("t", ["q"], StubSource(refs), max_papers=3)
    assert len(disc.papers) == 3


def test_evidence_bank_full_then_abstract_only_tail() -> None:
    papers = [
        PaperRef(paper_id="p0", abstract="abs0"),
        PaperRef(paper_id="p1", abstract="abs1"),
        PaperRef(paper_id="p2", abstract="abs2"),
    ]
    disc = Discovery(topic="t", papers=papers)
    evidence_map = {
        "p0": [Evidence(evidence_id="p0#0", paper_id="p0", claim_type="method", evidence_text="m0")]
    }
    source = StubSource(papers, evidence_map)

    bank = build_evidence_bank(disc, source, top_k=6, max_full_papers=1)

    # only the first paper got full retrieval
    assert source.evidence_calls == ["p0"]
    by_paper = {e.paper_id: e for e in bank}
    assert by_paper["p0"].evidence_text == "m0"
    # tail papers fall back to abstract-only evidence
    assert by_paper["p1"].source_kind == "abstract" and by_paper["p1"].evidence_text == "abs1"
    assert by_paper["p2"].evidence_text == "abs2"
