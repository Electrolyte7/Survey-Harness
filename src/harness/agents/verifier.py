from __future__ import annotations

import json
import logging
import re
from typing import Any

from ..schemas import ClaimCheck, EvidenceLedger, PaperCollection, VerificationIssue, VerificationReport
from ..utils.json_utils import extract_json_with_markers

EVIDENCE_RE = re.compile(r"<!--\s*evidence:\s*([^>]+?)\s*-->", re.IGNORECASE)
CITATION_LABEL_RE = re.compile(r"\[P(\d+)\]")
AUTHOR_YEAR_RE = re.compile(r"\b([A-Z][A-Za-z]+(?:\s+et al\.)?)\s*\((\d{4})\)")
REFERENCES_RE = re.compile(r"^#{1,6}\s+References\s*$", re.MULTILINE)


class VerifierAgent:
    def __init__(self, llm: Any | None = None, logger: logging.Logger | None = None, use_llm: bool = False) -> None:
        self.llm = llm
        self.logger = logger or logging.getLogger(__name__)
        self.use_llm = use_llm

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
        claim_candidates = _extract_claim_candidates(markdown, evidence)
        claim_checks = _rule_claim_checks(claim_candidates, valid_evidence_ids)
        if self.use_llm and self.llm is not None and claim_candidates:
            try:
                claim_checks = _semantic_claim_checks(self.llm, topic, claim_candidates, evidence, self.logger)
            except Exception as exc:
                self.logger.warning("LLM claim verification failed; using rule claim checks: %s", exc)

        for check in claim_checks:
            if check.status == "unsupported":
                issues.append(
                    VerificationIssue(
                        issue_type="unsupported_claim",
                        severity="high",
                        message=f"Claim is unsupported: {check.claim}",
                        suggestion=check.suggestion or "Revise the claim or attach stronger evidence.",
                    )
                )
            elif check.status == "weakly_supported":
                issues.append(
                    VerificationIssue(
                        issue_type="weak_claim_support",
                        severity="medium",
                        message=f"Claim is weakly supported: {check.claim}",
                        suggestion=check.suggestion or "Add more direct evidence or narrow the claim.",
                    )
                )

        supported_claim_count = sum(1 for check in claim_checks if check.status == "supported")
        unsupported_claim_count = sum(1 for check in claim_checks if check.status in {"weakly_supported", "unsupported"})
        unsupported_claims = (
            len(invalid_evidence)
            + len(invented_labels)
            + len(invented_author_year)
            + len(weak_sections)
            + unsupported_claim_count
        )
        report = VerificationReport(
            topic=topic,
            passed=unsupported_claims == 0 and not missing_references,
            issues=issues,
            supported_claims=supported_claim_count or len(valid_used_evidence),
            unsupported_claims=unsupported_claims,
            missing_references=missing_references,
            invented_references=sorted(invented_labels + invented_author_year),
            claim_checks=claim_checks,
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
    supported = sum(1 for check in report.claim_checks if check.status == "supported")
    weak = sum(1 for check in report.claim_checks if check.status == "weakly_supported")
    unsupported = sum(1 for check in report.claim_checks if check.status == "unsupported")
    lines = [
        "> Verification summary",
        f"> Status: {status}",
        f"> Checked claims: {len(report.claim_checks)}",
        f"> Supported: {supported}",
        f"> Weakly supported: {weak}",
        f"> Unsupported: {unsupported}",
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


def _extract_claim_candidates(markdown: str, evidence: EvidenceLedger, limit: int = 12) -> list[dict[str, Any]]:
    evidence_by_id = {item.evidence_id: item.text for item in evidence.evidence}
    body = _body_without_references(markdown)
    body = re.sub(r"```.*?```", "", body, flags=re.DOTALL)
    candidates: list[dict[str, Any]] = []
    for paragraph in re.split(r"\n\s*\n", body):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        paragraph_lines = [
            line
            for line in paragraph.splitlines()
            if not line.lstrip().startswith(("#", "|", ">"))
        ]
        paragraph = "\n".join(paragraph_lines).strip()
        if not paragraph:
            continue
        clean_claim = EVIDENCE_RE.sub("", paragraph).strip()
        clean_claim = re.sub(r"\s+", " ", clean_claim)
        if len(clean_claim) < 30:
            continue
        evidence_ids = _extract_evidence_ids(paragraph)
        candidates.append(
            {
                "claim_id": f"claim_{len(candidates) + 1:03d}",
                "claim": clean_claim[:900],
                "evidence_ids": evidence_ids,
                "evidence_texts": [
                    {
                        "evidence_id": evidence_id,
                        "text": _truncate(evidence_by_id.get(evidence_id, ""), 700),
                    }
                    for evidence_id in evidence_ids
                    if evidence_id in evidence_by_id
                ],
            }
        )
        if len(candidates) >= limit:
            break
    with_markers = [item for item in candidates if item["evidence_ids"]]
    without_markers = [item for item in candidates if not item["evidence_ids"]]
    return (with_markers + without_markers)[:limit]


def _rule_claim_checks(candidates: list[dict[str, Any]], valid_evidence_ids: set[str]) -> list[ClaimCheck]:
    return [_rule_claim_check(item, valid_evidence_ids) for item in candidates]


def _rule_claim_check(item: dict[str, Any], valid_evidence_ids: set[str]) -> ClaimCheck:
    ids = [evidence_id for evidence_id in item["evidence_ids"] if evidence_id in valid_evidence_ids]
    if ids:
        return ClaimCheck(
            claim_id=item.get("claim_id", ""),
            claim=item["claim"],
            status="supported",
            evidence_ids=ids,
            reason="The paragraph includes valid evidence markers.",
        )
    return ClaimCheck(
        claim_id=item.get("claim_id", ""),
        claim=item["claim"],
        status="weakly_supported",
        evidence_ids=[],
        reason="No valid evidence marker is attached to this claim.",
        suggestion="Attach evidence ids that directly support the paragraph.",
    )


def _semantic_claim_checks(
    llm: Any,
    topic: str,
    candidates: list[dict[str, Any]],
    evidence: EvidenceLedger,
    logger: logging.Logger | None = None,
) -> list[ClaimCheck]:
    valid_evidence_ids = {item.evidence_id for item in evidence.evidence}
    candidate_by_id = {item["claim_id"]: item for item in candidates}
    try:
        data = extract_json_with_markers(_call_llm(llm, _build_batch_prompt(topic, candidates), max_tokens=1800))
        checks_by_id = _sanitize_claim_checks(data.get("claim_checks"), candidate_by_id, valid_evidence_ids)
        if checks_by_id:
            return [
                checks_by_id.get(item["claim_id"]) or _rule_claim_check(item, valid_evidence_ids)
                for item in candidates
            ]
        raise ValueError("LLM verifier returned no usable batch claim checks.")
    except Exception as exc:
        if logger:
            logger.warning("LLM verifier batch failed; trying per-claim verification: %s", exc)

    checks: list[ClaimCheck] = []
    semantic_successes = 0
    for candidate in candidates:
        try:
            raw = _call_llm(llm, _build_single_claim_prompt(topic, candidate), max_tokens=600)
            data = extract_json_with_markers(raw)
            sanitized = _sanitize_single_claim_check(data, candidate, valid_evidence_ids)
            semantic_successes += 1
            checks.append(sanitized)
        except Exception:
            checks.append(_rule_claim_check(candidate, valid_evidence_ids))
    if logger:
        logger.info("LLM verifier per-claim succeeded: %s/%s.", semantic_successes, len(candidates))
    return checks


def _build_batch_prompt(topic: str, candidates: list[dict[str, Any]]) -> str:
    return (
        "You are verifying whether academic survey claims are supported by their attached evidence.\n"
        "Use ONLY the provided evidence texts. Do not add new citations or paper IDs.\n"
        "For each claim, return status as one of: supported, weakly_supported, unsupported.\n"
        "Return ONLY one JSON object wrapped by BEGIN_JSON and END_JSON.\n\n"
        "BEGIN_JSON\n"
        '{"claim_checks":[{"claim_id":"claim_001","status":"supported","evidence_ids":["evidence_001"],"reason":"...","suggestion":null}]}\n'
        "END_JSON\n\n"
        f"TOPIC: {topic}\n"
        f"CLAIMS:\n{json.dumps(candidates, ensure_ascii=False, indent=2)}"
    )


def _build_single_claim_prompt(topic: str, candidate: dict[str, Any]) -> str:
    return (
        "Verify whether one academic survey claim is supported by its attached evidence.\n"
        "Use ONLY the provided evidence text. Do not add new citations or paper IDs.\n"
        "Return ONLY one JSON object wrapped by BEGIN_JSON and END_JSON:\n"
        "BEGIN_JSON\n"
        '{"claim_id":"claim_001","status":"supported","evidence_ids":["evidence_001"],"reason":"...","suggestion":null}\n'
        "END_JSON\n\n"
        f"TOPIC: {topic}\n"
        f"CLAIM:\n{json.dumps(candidate, ensure_ascii=False, indent=2)}"
    )


def _sanitize_claim_checks(
    raw_checks: Any,
    candidate_by_id: dict[str, dict[str, Any]],
    valid_evidence_ids: set[str],
) -> dict[str, ClaimCheck]:
    if not isinstance(raw_checks, list):
        return {}
    checks: dict[str, ClaimCheck] = {}
    for raw in raw_checks:
        if not isinstance(raw, dict):
            continue
        claim_id = raw.get("claim_id")
        if not isinstance(claim_id, str) or claim_id not in candidate_by_id:
            continue
        checks[claim_id] = _sanitize_single_claim_check(raw, candidate_by_id[claim_id], valid_evidence_ids)
    return checks


def _sanitize_single_claim_check(
    raw: dict[str, Any],
    candidate: dict[str, Any],
    valid_evidence_ids: set[str],
) -> ClaimCheck:
    if raw.get("claim_id") != candidate.get("claim_id"):
        raise ValueError("LLM verifier returned a mismatched claim_id.")
    status = raw.get("status")
    if status not in {"supported", "weakly_supported", "unsupported"}:
        status = "weakly_supported"
    raw_evidence_ids = raw.get("evidence_ids")
    if not isinstance(raw_evidence_ids, list):
        raw_evidence_ids = candidate.get("evidence_ids", [])
    evidence_ids = [evidence_id for evidence_id in raw_evidence_ids if evidence_id in valid_evidence_ids]
    suggestion = raw.get("suggestion")
    return ClaimCheck(
        claim_id=candidate.get("claim_id", ""),
        claim=candidate["claim"],
        status=status,
        evidence_ids=list(dict.fromkeys(evidence_ids)),
        reason=str(raw.get("reason") or ""),
        suggestion=suggestion if isinstance(suggestion, str) else None,
    )


def _truncate(value: str, limit: int) -> str:
    value = " ".join((value or "").split())
    return value if len(value) <= limit else value[: limit - 3].rstrip() + "..."


def _call_llm(llm: Any, prompt: str, max_tokens: int) -> str:
    if hasattr(llm, "complete"):
        kwargs = {
            "messages": [
                {"role": "system", "content": "You verify claim support and return strict JSON."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "extra": {"thinking_mode": False},
        }
        try:
            response = llm.complete(**kwargs)
        except TypeError:
            kwargs.pop("extra", None)
            response = llm.complete(**kwargs)
        return response.content
    return llm.chat(prompt)
