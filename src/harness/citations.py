from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from typing import Any

from .schemas import CitationMention, CitationRecord, EvidenceCard, SectionDraft


def build_citation_bundle(evidence_cards: list[EvidenceCard]) -> tuple[list[CitationRecord], dict[str, str]]:
    groups: dict[str, list[EvidenceCard]] = defaultdict(list)
    for card in evidence_cards:
        groups[_canonical_key(card)].append(card)

    citation_records: list[CitationRecord] = []
    evidence_to_citation_id: dict[str, str] = {}
    used_keys: set[str] = set()

    for index, (canonical_key, cards) in enumerate(sorted(groups.items(), key=lambda item: item[0]), start=1):
        merged = _merge_cards(cards)
        citation_id = f"C{index:03d}"
        citation_key = _unique_citation_key(_build_citation_key(merged), used_keys)
        used_keys.add(citation_key)
        record = CitationRecord(
            citation_id=citation_id,
            citation_key=citation_key,
            display_name=_display_name(merged),
            authors=merged.authors,
            year=merged.year,
            title=merged.title,
            venue=merged.venue,
            doi=merged.doi,
            url=merged.source_url,
            evidence_ids=[card.evidence_id for card in cards],
            source_ids=[card.source_id for card in cards],
            canonical_key=canonical_key,
            confidence=max(card.confidence for card in cards),
            status="merged" if len(cards) > 1 else "resolved",
        )
        citation_records.append(record)
        for card in cards:
            evidence_to_citation_id[card.evidence_id] = citation_id
    return citation_records, evidence_to_citation_id


def build_citation_mentions(
    section_drafts: list[SectionDraft],
    evidence_to_citation_id: dict[str, str],
    citation_records: list[CitationRecord],
) -> list[CitationMention]:
    record_lookup = {record.citation_id: record for record in citation_records}
    mentions: list[CitationMention] = []
    counter = 1
    for draft in section_drafts:
        for paragraph in draft.paragraphs:
            citation_ids: list[str] = []
            evidence_ids: list[str] = []
            for claim in draft.claims:
                if claim.claim_id in paragraph.claim_ids:
                    for evidence_id in claim.evidence_ids:
                        if evidence_id not in evidence_ids:
                            evidence_ids.append(evidence_id)
                        citation_id = evidence_to_citation_id.get(evidence_id)
                        if citation_id and citation_id not in citation_ids:
                            citation_ids.append(citation_id)
            rendered = "; ".join(_format_in_text(record_lookup[citation_id]) for citation_id in citation_ids if citation_id in record_lookup)
            for citation_id in citation_ids:
                mentions.append(
                    CitationMention(
                        mention_id=f"M{counter:04d}",
                        citation_id=citation_id,
                        citation_key=record_lookup[citation_id].citation_key,
                        section_id=draft.section_id,
                        paragraph_id=paragraph.paragraph_id,
                        rendered_text=rendered,
                        evidence_ids=evidence_ids,
                    )
                )
                counter += 1
    return mentions


def format_paragraph_citation(
    evidence_ids: list[str],
    evidence_to_citation_id: dict[str, str],
    citation_records: list[CitationRecord],
) -> str:
    if not evidence_ids:
        return ""
    lookup = {record.citation_id: record for record in citation_records}
    citation_ids: list[str] = []
    for evidence_id in evidence_ids:
        citation_id = evidence_to_citation_id.get(evidence_id)
        if citation_id and citation_id not in citation_ids:
            citation_ids.append(citation_id)
    if not citation_ids:
        return ""
    rendered = "; ".join(_format_in_text(lookup[citation_id]) for citation_id in citation_ids if citation_id in lookup)
    return f" ({rendered})" if rendered else ""


def render_bibliography_markdown(citation_records: list[CitationRecord]) -> list[str]:
    lines: list[str] = []
    for index, record in enumerate(citation_records, start=1):
        authors = _format_author_list(record.authors)
        year = str(record.year) if record.year is not None else "n.d."
        title = record.title or record.display_name
        venue = f" {record.venue}." if record.venue else ""
        doi = f" DOI: {record.doi}." if record.doi else ""
        url = f" {record.url}." if record.url else ""
        lines.append(f"{index}. {authors} ({year}). {title}.{venue}{doi}{url} [{record.citation_key}]")
    return lines


def render_bibtex(citation_records: list[CitationRecord]) -> str:
    entries = [citation_to_bibtex(record) for record in citation_records]
    return "\n\n".join(entries) + ("\n" if entries else "")


def render_csl_json(citation_records: list[CitationRecord]) -> list[dict[str, Any]]:
    return [citation_to_csl(record) for record in citation_records]


def citation_to_bibtex(record: CitationRecord) -> str:
    entry_type = "article" if record.venue else "misc"
    fields: list[tuple[str, str]] = []
    if record.authors:
        fields.append(("author", " and ".join(_bibtex_author(author) for author in record.authors)))
    if record.year is not None:
        fields.append(("year", str(record.year)))
    if record.title:
        fields.append(("title", _escape_bibtex(record.title)))
    if record.venue:
        fields.append(("journal", _escape_bibtex(record.venue)))
    if record.doi:
        fields.append(("doi", _escape_bibtex(record.doi)))
    if record.url:
        fields.append(("url", _escape_bibtex(record.url)))
    if record.evidence_ids:
        fields.append(("note", _escape_bibtex(f"Evidence ids: {', '.join(record.evidence_ids)}")))
    field_lines = ",\n  ".join(f"{key} = {{{value}}}" for key, value in fields)
    return f"@{entry_type}{{{record.citation_key},\n  {field_lines}\n}}"


def citation_to_csl(record: CitationRecord) -> dict[str, Any]:
    return {
        "id": record.citation_key,
        "type": "article-journal" if record.venue else "document",
        "author": [{"family": _author_family(author)} for author in record.authors] or [{"literal": "Unknown"}],
        "title": record.title or record.display_name,
        "container-title": record.venue,
        "issued": {"date-parts": [[record.year]]} if record.year is not None else {},
        "DOI": record.doi,
        "URL": record.url,
        "note": f"Evidence ids: {', '.join(record.evidence_ids)}" if record.evidence_ids else "",
    }


def _merge_cards(cards: list[EvidenceCard]) -> EvidenceCard:
    seed = cards[0]
    authors = _merge_authors(card.authors for card in cards)
    years = [card.year for card in cards if card.year is not None]
    venues = [card.venue for card in cards if card.venue]
    dois = [card.doi for card in cards if card.doi]
    citation_keys = [card.citation_key for card in cards if card.citation_key]
    return EvidenceCard(
        evidence_id=seed.evidence_id,
        source_id=seed.source_id,
        title=seed.title or max((card.title for card in cards), key=len),
        quote=seed.quote,
        summary=seed.summary,
        query=seed.query,
        locator=seed.locator,
        source_url=seed.source_url,
        source_kind=seed.source_kind,
        confidence=max(card.confidence for card in cards),
        authors=authors,
        year=years[0] if years else None,
        venue=venues[0] if venues else "",
        doi=dois[0] if dois else "",
        citation_key=citation_keys[0] if citation_keys else "",
        tags=sorted({tag for card in cards for tag in card.tags}),
    )


def _canonical_key(card: EvidenceCard) -> str:
    if card.doi:
        return f"doi:{card.doi.lower().strip()}"
    author_key = _author_key(card.authors)
    year_key = str(card.year or "na")
    title_key = _normalize_text(card.title)
    return f"title:{title_key}|authors:{author_key}|year:{year_key}"


def _build_citation_key(card: EvidenceCard) -> str:
    surname = _author_surname(card.authors[0]) if card.authors else _title_token(card.title)
    year = str(card.year) if card.year is not None else "n.d."
    return _slugify(f"{surname}{year}")


def _unique_citation_key(base: str, used: set[str]) -> str:
    candidate = base or "citation"
    suffix = ord("a")
    while candidate in used:
        candidate = f"{base}{chr(suffix)}"
        suffix += 1
    return candidate


def _display_name(card: EvidenceCard) -> str:
    authors = _format_author_list(card.authors)
    year = str(card.year) if card.year is not None else "n.d."
    title = card.title or "Untitled source"
    return f"{authors} ({year}). {title}"


def _format_in_text(record: CitationRecord) -> str:
    authors = record.authors
    year = str(record.year) if record.year is not None else "n.d."
    if not authors:
        return f"{_title_token(record.title)}, {year}"
    if len(authors) == 1:
        return f"{_author_surname(authors[0])}, {year}"
    if len(authors) == 2:
        return f"{_author_surname(authors[0])} & {_author_surname(authors[1])}, {year}"
    return f"{_author_surname(authors[0])} et al., {year}"


def _format_author_list(authors: list[str]) -> str:
    if not authors:
        return "Unknown"
    if len(authors) == 1:
        return authors[0]
    if len(authors) == 2:
        return f"{authors[0]} & {authors[1]}"
    return f"{authors[0]} et al."


def _merge_authors(author_lists: Any) -> list[str]:
    merged: list[str] = []
    for authors in author_lists:
        for author in authors:
            if author and author not in merged:
                merged.append(author)
    return merged


def _author_key(authors: list[str]) -> str:
    return "|".join(_normalize_text(author) for author in authors[:3])


def _author_surname(author: str) -> str:
    author = author.strip()
    if "," in author:
        return author.split(",", 1)[0].strip()
    parts = author.split()
    return parts[-1] if parts else author


def _author_family(author: str) -> str:
    return _author_surname(author)


def _title_token(title: str) -> str:
    tokens = [token for token in re.split(r"[^A-Za-z0-9]+", title) if token]
    return tokens[0] if tokens else "source"


def _normalize_text(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def _slugify(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "-", value).strip("-").lower()
    return slug or "citation"


def _escape_bibtex(value: str) -> str:
    return value.replace("{", "\\{").replace("}", "\\}")


def _bibtex_author(author: str) -> str:
    author = author.strip()
    if "," in author:
        return author
    parts = author.split()
    if len(parts) <= 1:
        return author
    return f"{parts[-1]}, {' '.join(parts[:-1])}"
