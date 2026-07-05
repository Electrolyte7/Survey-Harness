from __future__ import annotations

from pathlib import Path

from src.harness.bibliography import render_author_year_bibliography
from src.harness.citations import build_citation_bundle, build_citation_mentions, format_paragraph_citation
from src.harness.schemas import Claim, DraftParagraph, EvidenceCard, SectionDraft


def _card(evidence_id: str, source_id: str, *, doi: str = "", citation_key: str = "", year: int = 2024) -> EvidenceCard:
    return EvidenceCard(
        evidence_id=evidence_id,
        source_id=source_id,
        title="Shared Title",
        quote="Shared quote",
        summary="Shared summary",
        query="test query",
        source_url=f"https://example.com/{source_id}",
        authors=["Ada Lovelace", "Grace Hopper"],
        year=year,
        venue="Journal of Survey Harnesses",
        doi=doi,
        citation_key=citation_key,
        tags=["test"],
    )


def test_citation_bundle_deduplicates_by_doi_and_formats_author_year() -> None:
    cards = [
        _card("E001", "source-a", doi="10.1234/example.1", citation_key="lovelace2024"),
        _card("E002", "source-b", doi="10.1234/example.1", citation_key="hopper2024"),
    ]

    citation_records, evidence_to_citation_id = build_citation_bundle(cards)

    assert len(citation_records) == 1
    assert evidence_to_citation_id == {"E001": "C001", "E002": "C001"}
    bibliography_lines = render_author_year_bibliography(citation_records)
    assert bibliography_lines[0].startswith("1. Ada Lovelace & Grace Hopper (2024). Shared Title.")
    assert "[lovelace2024]" in bibliography_lines[0]


def test_citation_mentions_render_from_evidence_ids() -> None:
    card = _card("E001", "source-a", doi="10.1234/example.2", citation_key="lovelace2024")
    citation_records, evidence_to_citation_id = build_citation_bundle([card])
    draft = SectionDraft(
        section_id="S01",
        title="Introduction",
        claims=[Claim(claim_id="S01.c1", text="Claim", evidence_ids=["E001"])],
        paragraphs=[DraftParagraph(paragraph_id="S01.p1", text="Claim.", claim_ids=["S01.c1"])],
        evidence_ids=["E001"],
    )

    mentions = build_citation_mentions([draft], evidence_to_citation_id, citation_records)

    assert len(mentions) == 1
    assert mentions[0].citation_key == "lovelace2024"
    assert mentions[0].rendered_text.startswith("Lovelace")
    assert format_paragraph_citation(["E001"], evidence_to_citation_id, citation_records) == " (Lovelace & Hopper, 2024)"
