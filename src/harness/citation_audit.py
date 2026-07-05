from __future__ import annotations

import re
from typing import Any

from .schemas import Discovery, Evidence, PaperRef, VerifiedSurvey


def build_reference_records(discovery: Discovery, evidences: list[Evidence]) -> list[dict[str, Any]]:
    evidence_by_paper: dict[str, list[str]] = {}
    for evidence in evidences:
        evidence_by_paper.setdefault(evidence.paper_id, []).append(evidence.evidence_id)

    used_keys: set[str] = set()
    references: list[dict[str, Any]] = []
    for paper in discovery.papers:
        evidence_ids = evidence_by_paper.get(paper.paper_id, [])
        if not evidence_ids:
            continue
        key = _unique_key(_citation_key(paper), used_keys)
        used_keys.add(key)
        references.append(
            {
                "paper_id": paper.paper_id,
                "citation_key": key,
                "title": paper.title,
                "authors": paper.authors,
                "year": paper.year,
                "venue": paper.venue,
                "doi": paper.doi,
                "url": paper.url,
                "source": paper.source,
                "evidence_ids": evidence_ids,
            }
        )
    return references


def audit_evidence_citations(
    discovery: Discovery,
    evidences: list[Evidence],
    verified: VerifiedSurvey,
) -> dict[str, Any]:
    paper_ids = {paper.paper_id for paper in discovery.papers}
    evidence_by_id = {evidence.evidence_id: evidence for evidence in evidences}
    references = build_reference_records(discovery, evidences)
    findings: list[dict[str, Any]] = []

    for evidence in evidences:
        if evidence.paper_id not in paper_ids:
            findings.append(
                _finding(
                    "high",
                    "evidence",
                    evidence.evidence_id,
                    f"Evidence points to unknown paper_id: {evidence.paper_id}",
                    "repair_evidence_bank",
                )
            )
        if not _has_traceable_locator(evidence):
            findings.append(
                _finding(
                    "low",
                    "evidence",
                    evidence.evidence_id,
                    "Evidence has weak provenance metadata; doc_id/page/offset are missing.",
                    "review_source_locator",
                )
            )

    verdict_by_claim = {verdict.claim_id: verdict for verdict in verified.verdicts}
    cited_evidence_ids: set[str] = set()
    for section in verified.draft.sections:
        for claim in section.claims:
            verdict = verdict_by_claim.get(claim.claim_id)
            if not claim.citations and not claim.is_speculation:
                status = verdict.status if verdict else "missing_verdict"
                if status not in {"uncited", "not_applicable"}:
                    findings.append(
                        _finding(
                            "medium",
                            "claim",
                            claim.claim_id,
                            "Factual claim has no citation and was not marked uncited/not_applicable.",
                            "fix_citation_or_verdict",
                        )
                    )
            for citation in claim.citations:
                cited_evidence_ids.add(citation)
                if citation not in evidence_by_id:
                    findings.append(
                        _finding(
                            "high",
                            "claim",
                            claim.claim_id,
                            f"Claim cites missing evidence_id: {citation}",
                            "remove_or_rebuild_citation",
                        )
                    )

    used_reference_ids = {
        evidence_by_id[eid].paper_id for eid in cited_evidence_ids if eid in evidence_by_id
    }
    for reference in references:
        if reference["paper_id"] not in used_reference_ids:
            findings.append(
                _finding(
                    "low",
                    "reference",
                    reference["citation_key"],
                    "Reference has evidence rows but is not cited by any final claim.",
                    "keep_or_prune_reference",
                )
            )
        if not reference["title"] or not reference["authors"] or reference["year"] is None:
            findings.append(
                _finding(
                    "medium",
                    "reference",
                    reference["citation_key"],
                    "Reference is missing title, authors, or year.",
                    "review_reference_metadata",
                )
            )

    summary: dict[str, int] = {}
    for finding in findings:
        summary[finding["severity"]] = summary.get(finding["severity"], 0) + 1
    return {
        "ok": True,
        "summary": summary,
        "claim_count": sum(len(section.claims) for section in verified.draft.sections),
        "evidence_count": len(evidences),
        "reference_count": len(references),
        "cited_evidence_count": len(cited_evidence_ids),
        "findings": findings,
        "references": references,
    }


def render_references_bib(references: list[dict[str, Any]]) -> str:
    entries = []
    for ref in references:
        fields = []
        if ref.get("authors"):
            fields.append(("author", " and ".join(_bibtex_author(author) for author in ref["authors"])))
        if ref.get("year") is not None:
            fields.append(("year", str(ref["year"])))
        if ref.get("title"):
            fields.append(("title", _escape_bibtex(ref["title"])))
        if ref.get("venue"):
            fields.append(("journal", _escape_bibtex(ref["venue"])))
        if ref.get("doi"):
            fields.append(("doi", _escape_bibtex(ref["doi"])))
        if ref.get("url"):
            fields.append(("url", _escape_bibtex(ref["url"])))
        if ref.get("evidence_ids"):
            fields.append(("note", _escape_bibtex(f"Evidence ids: {', '.join(ref['evidence_ids'])}")))
        field_lines = ",\n  ".join(f"{key} = {{{value}}}" for key, value in fields)
        entries.append(f"@article{{{ref['citation_key']},\n  {field_lines}\n}}")
    return "\n\n".join(entries) + ("\n" if entries else "")


def render_references_csl(references: list[dict[str, Any]]) -> list[dict[str, Any]]:
    csl = []
    for ref in references:
        csl.append(
            {
                "id": ref["citation_key"],
                "type": "article-journal" if ref.get("venue") else "document",
                "author": [{"family": _author_surname(author)} for author in ref.get("authors", [])]
                or [{"literal": "Unknown"}],
                "title": ref.get("title") or ref["citation_key"],
                "container-title": ref.get("venue") or "",
                "issued": {"date-parts": [[ref["year"]]]} if ref.get("year") is not None else {},
                "DOI": ref.get("doi") or "",
                "URL": ref.get("url") or "",
                "note": f"Evidence ids: {', '.join(ref.get('evidence_ids', []))}",
            }
        )
    return csl


def _finding(
    severity: str,
    category: str,
    subject: str,
    message: str,
    repair_action: str,
) -> dict[str, str]:
    return {
        "severity": severity,
        "category": category,
        "subject": subject,
        "message": message,
        "repair_action": repair_action,
    }


def _has_traceable_locator(evidence: Evidence) -> bool:
    if evidence.source_kind == "abstract":
        return True
    return bool(evidence.doc_id or evidence.chunk_id or evidence.page is not None or evidence.offset is not None)


def _citation_key(paper: PaperRef) -> str:
    author = _author_surname(paper.authors[0]) if paper.authors else _title_token(paper.title)
    year = str(paper.year or "nd")
    title = _title_token(paper.title)
    return _slugify(f"{author}{year}{title}")


def _unique_key(base: str, used: set[str]) -> str:
    base = base or "reference"
    candidate = base
    suffix = ord("a")
    while candidate in used:
        candidate = f"{base}{chr(suffix)}"
        suffix += 1
    return candidate


def _author_surname(author: str) -> str:
    author = author.strip()
    if "," in author:
        return author.split(",", 1)[0].strip()
    parts = author.split()
    return parts[-1] if parts else author


def _title_token(title: str) -> str:
    tokens = [token for token in re.split(r"[^A-Za-z0-9]+", title) if token]
    return tokens[0] if tokens else "source"


def _slugify(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "", value).lower() or "reference"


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
