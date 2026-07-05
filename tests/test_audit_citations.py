from __future__ import annotations

from src.harness.audit_citations import audit_citations
from src.harness.schemas import AuditFinding, Claim, CitationMention, CitationRecord, DraftParagraph, EvidenceCard, SectionDraft


def test_audit_citations_flags_missing_metadata_and_bad_mentions() -> None:
    citation_records = [
        CitationRecord(
            citation_id="C001",
            citation_key="broken2024",
            display_name="Broken Entry",
            authors=[],
            year=None,
            title="",
            venue="",
            doi="not-a-doi",
            url="",
            evidence_ids=["E001"],
            source_ids=["S001"],
            canonical_key="broken",
        )
    ]
    citation_mentions = [
        CitationMention(
            mention_id="M0001",
            citation_id="C001",
            citation_key="broken2024",
            section_id="S01",
            paragraph_id="S01.p1",
            rendered_text="Broken Entry",
            evidence_ids=["E999"],
        )
    ]
    evidence_cards = [
        EvidenceCard(
            evidence_id="E001",
            source_id="S001",
            title="Support Title",
            quote="Quote",
            summary="Summary",
            query="query",
            source_url="https://example.com/source",
            authors=["Ada Lovelace"],
            year=2024,
            venue="Journal",
            doi="10.1234/example.4",
            citation_key="support2024",
            tags=["test"],
        )
    ]
    section_drafts = [
        SectionDraft(
            section_id="S01",
            title="Introduction",
            claims=[Claim(claim_id="S01.c1", text="Claim", evidence_ids=["E001"])],
            paragraphs=[DraftParagraph(paragraph_id="S01.p1", text="Claim.", claim_ids=["S01.c1"])],
            evidence_ids=["E001"],
        )
    ]

    findings = audit_citations(citation_records, citation_mentions, evidence_cards, section_drafts)

    assert findings
    assert any(f.verdict == "unsupported" and f.citation_id == "C001" for f in findings)
    assert any(f.verdict == "mismatch" and f.reference_key == "broken2024" for f in findings)
