from __future__ import annotations

import logging
import re

from ..schemas import EvidenceLedger, PaperCollection, VerificationIssue, VerificationReport

EVIDENCE_RE = re.compile(r"<!--\s*evidence:\s*([^>]+?)\s*-->", re.IGNORECASE)
CITATION_LABEL_RE = re.compile(r"\[P(\d+)\]")
AUTHOR_YEAR_RE = re.compile(r"\b([A-Z][A-Za-z]+(?:\s+et al\.)?)\s*\((\d{4})\)")
REFERENCES_RE = re.compile(r"^## References\s*$", re.MULTILINE)


class VerifierAgent:
    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.logger = logger or logging.getLogger(__name__)

    def verify(
        self,
        topic: str,
        markdown: str,
        papers: PaperCollection,
        evidence: EvidenceLedger,
    ) -> tuple[VerificationReport, str]:
        issues: list[VerificationIssue] = []
        valid_evidence_ids = {item.evidence_id for item in evidence.evidence}
        valid_labels = {f"P{idx}" for idx, _ in enumerate(papers.papers, start=1)}
        valid_author_year = _valid_author_year_citations(papers)

        used_evidence_ids = _extract_evidence_ids(markdown)
        invalid_evidence = sorted({eid for eid in used_evidence_ids if eid not in valid_evidence_ids})
        for eid in invalid_evidence:
            issues.append(
                VerificationIssue(
                    issue_type="missing_evidence",
                    severity="high",
                    message=f"Evidence marker references unknown evidence id: {eid}.",
                    suggestion="Remove the marker or add the evidence chunk to evidence.json.",
                )
            )

        reference_labels = _reference_labels(markdown)
        body_labels = {
            f"P{match.group(1)}"
            for match in CITATION_LABEL_RE.finditer(_body_without_references(markdown))
        }
        invented_labels = sorted((body_labels | reference_labels) - valid_labels)
        missing_references = sorted(body_labels - reference_labels)

        for label in invented_labels:
            issues.append(
                VerificationIssue(
                    issue_type="invented_reference",
                    severity="high",
                    message=f"Citation or reference label [{label}] is not present in papers.json.",
                    suggestion="Use only paper labels derived from papers.json.",
                )
            )
        for label in missing_references:
            issues.append(
                VerificationIssue(
                    issue_type="missing_reference",
                    severity="medium",
                    message=f"Body citation [{label}] is not listed in References.",
                    suggestion="Add the corresponding paper to References or remove the citation.",
                )
            )

        invented_author_year = sorted(
            {
                f"{match.group(1)} ({match.group(2)})"
                for match in AUTHOR_YEAR_RE.finditer(markdown)
                if f"{match.group(1)} ({match.group(2)})" not in valid_author_year
            }
        )
        for citation in invented_author_year:
            issues.append(
                VerificationIssue(
                    issue_type="invented_citation",
                    severity="medium",
                    message=f"Possible author-year citation not found in papers.json: {citation}.",
                    suggestion="Convert to a valid [P#] citation or add the paper metadata.",
                )
            )

        weak_sections = _sections_without_evidence(markdown)
        for section in weak_sections:
            issues.append(
                VerificationIssue(
                    issue_type="weak_support",
                    severity="medium",
                    message=f"Section lacks an evidence marker: {section}.",
                    location=section,
                    suggestion="Add evidence ids that support the section's main claims.",
                )
            )

        valid_used_evidence = [eid for eid in used_evidence_ids if eid in valid_evidence_ids]
        unsupported_claims = len(invalid_evidence) + len(invented_labels) + len(invented_author_year) + len(weak_sections)
        report = VerificationReport(
            topic=topic,
            passed=unsupported_claims == 0 and not missing_references,
            issues=issues,
            supported_claims=len(valid_used_evidence),
            unsupported_claims=unsupported_claims,
            missing_references=missing_references,
            invented_references=sorted(invented_labels + invented_author_year),
        )
        return report, _verified_markdown(markdown, report)


def _extract_evidence_ids(markdown: str) -> list[str]:
    ids: list[str] = []
    for match in EVIDENCE_RE.finditer(markdown):
        raw_ids = match.group(1).replace(";", ",").split(",")
        ids.extend(item.strip() for item in raw_ids if item.strip())
    return ids


def _body_without_references(markdown: str) -> str:
    match = REFERENCES_RE.search(markdown)
    return markdown[: match.start()] if match else markdown


def _reference_labels(markdown: str) -> set[str]:
    match = REFERENCES_RE.search(markdown)
    if not match:
        return set()
    references = markdown[match.end() :]
    return {f"P{label}" for label in CITATION_LABEL_RE.findall(references)}


def _valid_author_year_citations(papers: PaperCollection) -> set[str]:
    valid: set[str] = set()
    for paper in papers.papers:
        if not paper.authors or paper.year is None:
            continue
        first_author = paper.authors[0].split()[-1]
        valid.add(f"{first_author} ({paper.year})")
        valid.add(f"{first_author} et al. ({paper.year})")
    return valid


def _sections_without_evidence(markdown: str) -> list[str]:
    required = {
        "Abstract",
        "Introduction",
        "Background and Problem Definition",
        "Taxonomy of Existing Methods",
        "Representative Methods",
        "Method Comparison",
        "Challenges and Future Directions",
        "Conclusion",
    }
    sections = _split_sections(markdown)
    return [
        title
        for title, content in sections.items()
        if title in required and not EVIDENCE_RE.search(content)
    ]


def _split_sections(markdown: str) -> dict[str, str]:
    matches = list(re.finditer(r"^##\s+(.+?)\s*$", markdown, flags=re.MULTILINE))
    sections: dict[str, str] = {}
    for idx, match in enumerate(matches):
        title = match.group(1).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(markdown)
        sections[title] = markdown[start:end]
    return sections


def _verified_markdown(markdown: str, report: VerificationReport) -> str:
    status = "passed" if report.passed else "issues found"
    lines = [
        "> Verification summary",
        f"> Status: {status}",
        f"> Supported evidence markers: {report.supported_claims}",
        f"> Issues: {len(report.issues)}",
        "",
    ]
    if report.issues:
        lines.extend(["## Verification Issues", ""])
        for issue in report.issues:
            location = f" ({issue.location})" if issue.location else ""
            lines.append(f"- **{issue.severity}** `{issue.issue_type}`{location}: {issue.message}")
        lines.append("")
    return "\n".join(lines) + markdown
