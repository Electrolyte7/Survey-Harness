from __future__ import annotations

from src.harness.citations import build_citation_map, citation_map_markdown
from src.harness.schemas import Evidence


def test_build_citation_map_assigns_stable_numbers_to_evidence() -> None:
    evidence = [
        Evidence(evidence_id="paper-a#0", paper_id="paper-a", evidence_text="A"),
        Evidence(evidence_id="paper-b#0", paper_id="paper-b", evidence_text="B"),
    ]

    citation_map = build_citation_map(evidence)

    assert citation_map.number_by_evidence_id == {"paper-a#0": 1, "paper-b#0": 2}
    assert citation_map.evidence_id_by_number == {1: "paper-a#0", 2: "paper-b#0"}


def test_citation_map_markdown_exposes_numeric_to_evidence_mapping() -> None:
    citation_map = build_citation_map(
        [Evidence(evidence_id="paper-a#0", paper_id="paper-a", evidence_text="A")]
    )

    markdown = citation_map_markdown(citation_map)

    assert "## Appendix: citation map" in markdown
    assert "- [1] `paper-a#0`" in markdown
