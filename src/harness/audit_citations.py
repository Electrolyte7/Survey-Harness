from __future__ import annotations

import re
from collections import defaultdict

from .citations import _format_in_text
from .schemas import AuditFinding, CitationMention, CitationRecord, EvidenceCard, SectionDraft


def audit_citations(
    citation_records: list[CitationRecord],
    citation_mentions: list[CitationMention],
    evidence_cards: list[EvidenceCard],
    section_drafts: list[SectionDraft],
) -> list[AuditFinding]:
    findings: list[AuditFinding] = []
    record_lookup = {record.citation_id: record for record in citation_records}
    evidence_lookup = {card.evidence_id: card for card in evidence_cards}
    claim_evidence = _claim_evidence_map(section_drafts)

    seen_keys: dict[str, str] = {}
    for record in citation_records:
        if not record.title:
            findings.append(_finding("citation", record.citation_id, record.citation_key, "unsupported", "Citation record has no title.", "review", "high"))
        if record.year is None:
            findings.append(_finding("citation", record.citation_id, record.citation_key, "mismatch", "Citation record is missing a year.", "review", "medium"))
        if not record.authors:
            findings.append(_finding("citation", record.citation_id, record.citation_key, "unsupported", "Citation record is missing authors.", "review", "medium"))
        if record.doi and not re.match(r"^10\.\d{4,9}/\S+$", record.doi):
            findings.append(_finding("citation", record.citation_id, record.citation_key, "mismatch", f"DOI does not look valid: {record.doi}", "review", "high"))
        if record.citation_key in seen_keys and seen_keys[record.citation_key] != record.citation_id:
            findings.append(_finding("citation", record.citation_id, record.citation_key, "mismatch", "Duplicate citation key detected.", "merge", "high"))
        seen_keys[record.citation_key] = record.citation_id
        if len(record.evidence_ids) > 1:
            titles = {evidence_lookup[eid].title for eid in record.evidence_ids if eid in evidence_lookup}
            if len(titles) > 1:
                findings.append(_finding("citation", record.citation_id, record.citation_key, "conflict", "Merged evidence cards have divergent titles and should be reviewed.", "review", "medium"))
            years = {evidence_lookup[eid].year for eid in record.evidence_ids if eid in evidence_lookup}
            authors = {
                tuple(evidence_lookup[eid].authors)
                for eid in record.evidence_ids
                if eid in evidence_lookup
            }
            if len({year for year in years if year is not None}) > 1 or len(authors) > 1:
                findings.append(_finding("citation", record.citation_id, record.citation_key, "conflict", "Merged evidence cards disagree on authors or year and need adjudication.", "review", "high"))

    for mention in citation_mentions:
        record = record_lookup.get(mention.citation_id)
        if record is None:
            findings.append(_finding("citation", mention.mention_id, mention.citation_key, "unsupported", "Citation mention does not resolve to a bibliography entry.", "fix", "high"))
            continue
        if not mention.evidence_ids:
            findings.append(_finding("citation", mention.mention_id, mention.citation_key, "unsupported", "Citation mention has no supporting evidence ids.", "fix", "high"))
            continue
        if not set(mention.evidence_ids) & set(record.evidence_ids):
            findings.append(_finding("citation", mention.mention_id, mention.citation_key, "mismatch", "Citation mention evidence does not overlap the bibliography record evidence.", "review", "high"))
        claim_ids = [claim_id for claim_id, evidence_ids in claim_evidence.items() if set(mention.evidence_ids) & set(evidence_ids)]
        expected_rendered = "; ".join(_format_in_text(record_lookup[citation_id]) for citation_id in record.evidence_ids if citation_id in record_lookup)
        if mention.rendered_text and expected_rendered and mention.rendered_text != expected_rendered:
            findings.append(_finding("citation", mention.mention_id, mention.citation_key, "mismatch", "Citation mention text does not match the canonical author-year rendering.", "review", "medium"))
        if not claim_ids:
            findings.append(_finding("citation", mention.mention_id, mention.citation_key, "conflict", "Citation mention is not linked to any claim evidence path.", "review", "medium"))

    for citation_id, record in record_lookup.items():
        if citation_id not in {mention.citation_id for mention in citation_mentions}:
            findings.append(_finding("citation", citation_id, record.citation_key, "warning", "Bibliography entry is not cited in the manuscript.", "keep", "low"))

    return findings


def _claim_evidence_map(section_drafts: list[SectionDraft]) -> dict[str, list[str]]:
    mapping: dict[str, list[str]] = defaultdict(list)
    for draft in section_drafts:
        for claim in draft.claims:
            mapping[claim.claim_id].extend(claim.evidence_ids)
    return mapping


def _finding(
    category: str,
    subject_id: str,
    reference_key: str,
    verdict: str,
    reason: str,
    repair_action: str,
    severity: str,
) -> AuditFinding:
    return AuditFinding(
        category=category,
        claim_id=subject_id if category == "section" else "",
        citation_id=subject_id if category == "citation" else "",
        reference_key=reference_key,
        verdict=verdict,
        reason=reason,
        repair_action=repair_action,
        severity=severity,
    )
