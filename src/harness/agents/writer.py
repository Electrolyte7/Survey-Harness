from __future__ import annotations

import json
import logging
import re
from typing import Any

from ..schemas import EvidenceLedger, Paper, PaperCollection, SynthesisOutput, SurveyDraft
from ..utils.authors import dedupe_authors

EVIDENCE_RE = re.compile(r"<!--\s*evidence:\s*([^>]+?)\s*-->", re.IGNORECASE)
CITATION_LABEL_RE = re.compile(r"\[P(\d+)\]")
REFERENCES_RE = re.compile(r"^#{1,6}\s+References\s*$", re.MULTILINE)


class WriterAgent:
    def __init__(self, llm: Any | None = None, logger: logging.Logger | None = None, use_llm: bool = False) -> None:
        self.llm = llm
        self.logger = logger or logging.getLogger(__name__)
        self.use_llm = use_llm

    def write(
        self,
        topic: str,
        papers: PaperCollection,
        evidence: EvidenceLedger,
        synthesis: SynthesisOutput,
    ) -> SurveyDraft:
        if self.use_llm and self.llm is not None:
            try:
                return self._write_with_llm(topic, papers, evidence, synthesis)
            except Exception as exc:
                self.logger.warning("LLM writer failed; falling back to deterministic writer: %s", exc)

        return self._deterministic_write(topic, papers, evidence, synthesis)

    def _deterministic_write(
        self,
        topic: str,
        papers: PaperCollection,
        evidence: EvidenceLedger,
        synthesis: SynthesisOutput,
    ) -> SurveyDraft:
        paper_labels = {paper.paper_id: f"P{idx}" for idx, paper in enumerate(papers.papers, start=1)}
        evidence_by_id = {item.evidence_id: item for item in evidence.evidence}
        used_evidence_ids: list[str] = []

        def marker(ids: list[str]) -> str:
            valid = [eid for eid in ids if eid in evidence_by_id]
            used_evidence_ids.extend(valid)
            return f"<!-- evidence: {', '.join(valid)} -->" if valid else ""

        lines: list[str] = [
            f"# {topic}: A Survey",
            "",
            "## Abstract",
            (
                f"This survey reviews {topic} through a compact, evidence-grounded demo corpus. "
                "It organizes the area into a taxonomy, compares representative methods, "
                "and highlights open challenges for future research."
            ),
            marker(_first_evidence(synthesis)),
            "",
            "## Introduction",
            (
                f"{topic} research is best understood as an interaction between problem formulation, "
                "model design, and evaluation practice. The papers in this corpus show how survey claims "
                "can be traced back to explicit paper and evidence identifiers."
            ),
            marker(_first_evidence(synthesis)),
            "",
            "## Background and Problem Definition",
            (
                f"For {topic}, background sections should define the target system, available observations, "
                "decision context, and the scope of claims. The demo evidence emphasizes that representation, "
                "prediction, and downstream use should be evaluated together."
            ),
            marker(_evidence_from_taxonomy(synthesis, 0)),
            "",
            "## Taxonomy of Existing Methods",
        ]

        for category in synthesis.taxonomy:
            labels = _paper_refs(category.representative_paper_ids, paper_labels)
            lines.extend(
                [
                    f"### {category.name}",
                    f"{category.description} Representative papers: {labels}.",
                    marker(category.evidence_ids),
                    "",
                ]
            )

        lines.extend(["## Representative Methods"])
        for item in synthesis.method_comparison:
            labels = _paper_refs(item.representative_paper_ids, paper_labels)
            lines.extend(
                [
                    f"### {item.method}",
                    f"{item.core_idea} This method is represented by {labels}.",
                    f"Strengths: {'; '.join(item.strengths)}",
                    f"Limitations: {'; '.join(item.limitations)}",
                    marker(item.evidence_ids),
                    "",
                ]
            )

        lines.extend(
            [
                "## Method Comparison",
                "The method comparison suggests that progress depends on aligning modeling assumptions, "
                "evaluation metrics, and deployment needs rather than optimizing any one component in isolation.",
                marker(_evidence_from_methods(synthesis)),
                "",
                "## Challenges and Future Directions",
            ]
        )
        for challenge in synthesis.open_challenges:
            lines.extend(
                [
                    f"### {challenge.challenge}",
                    challenge.description,
                    marker(challenge.evidence_ids),
                    "",
                ]
            )

        lines.extend(
            [
                "## Conclusion",
                (
                    f"A useful {topic} survey should preserve traceability from claims to papers, "
                    "make comparison dimensions explicit, and mark weak evidence before polishing."
                ),
                marker(_first_evidence(synthesis)),
                "",
                "## References",
            ]
        )
        for idx, paper in enumerate(papers.papers, start=1):
            lines.append(_format_reference(idx, paper))

        unique_evidence_ids = list(dict.fromkeys(used_evidence_ids))
        used_paper_ids = [paper.paper_id for paper in papers.papers]
        return SurveyDraft(
            topic=topic,
            markdown="\n".join(lines).rstrip() + "\n",
            used_paper_ids=used_paper_ids,
            used_evidence_ids=unique_evidence_ids,
        )

    def _write_with_llm(
        self,
        topic: str,
        papers: PaperCollection,
        evidence: EvidenceLedger,
        synthesis: SynthesisOutput,
    ) -> SurveyDraft:
        prompt = _build_writer_prompt(topic, papers, evidence, synthesis)
        markdown = (_call_llm(self.llm, prompt, max_tokens=3200) or "").strip()
        if not markdown:
            raise ValueError("LLM writer returned empty output.")
        if len(markdown) < 300 and not _has_second_level_heading(markdown):
            raise ValueError("LLM writer output is too short and lacks section structure.")
        markdown = _sanitize_markdown(markdown, topic, papers, evidence, self.logger)
        if _looks_like_thinking_output(markdown) and _survey_heading_count(markdown) == 0:
            raise ValueError("LLM writer returned planning notes instead of survey content.")
        used_evidence_ids = _extract_valid_evidence_ids(markdown, evidence)
        if not used_evidence_ids:
            raise ValueError("LLM writer output has no valid evidence markers.")
        used_paper_ids = _extract_used_paper_ids(markdown, papers)
        return SurveyDraft(
            topic=topic,
            markdown=markdown.rstrip() + "\n",
            used_paper_ids=used_paper_ids,
            used_evidence_ids=used_evidence_ids,
        )


def _format_reference(idx: int, paper: Paper) -> str:
    year = paper.year if paper.year is not None else "n.d."
    source = f"; source: {paper.source}"
    venue = f"; {paper.venue}" if paper.venue else ""
    authors = ", ".join(dedupe_authors(paper.authors)) if paper.authors else "Unknown authors"
    return f"- [P{idx}] {authors}. {paper.title}. {year}{venue}{source}."


def _paper_refs(paper_ids: list[str], labels: dict[str, str]) -> str:
    refs = [f"[{labels[paper_id]}]" for paper_id in paper_ids if paper_id in labels]
    return ", ".join(refs) if refs else "the available corpus"


def _first_evidence(synthesis: SynthesisOutput) -> list[str]:
    for group in (synthesis.taxonomy, synthesis.method_comparison, synthesis.open_challenges):
        for item in group:
            if item.evidence_ids:
                return item.evidence_ids[:2]
    return []


def _evidence_from_taxonomy(synthesis: SynthesisOutput, index: int) -> list[str]:
    if index < len(synthesis.taxonomy):
        return synthesis.taxonomy[index].evidence_ids[:3]
    return _first_evidence(synthesis)


def _evidence_from_methods(synthesis: SynthesisOutput) -> list[str]:
    ids: list[str] = []
    for item in synthesis.method_comparison:
        ids.extend(item.evidence_ids[:1])
    return ids[:5]


def _build_writer_prompt(
    topic: str,
    papers: PaperCollection,
    evidence: EvidenceLedger,
    synthesis: SynthesisOutput,
) -> str:
    reference_map = [
        {
            "label": f"P{idx}",
            "paper_id": paper.paper_id,
            "title": paper.title,
            "authors": paper.authors,
            "year": paper.year,
            "venue": paper.venue,
            "source": paper.source,
        }
        for idx, paper in enumerate(papers.papers, start=1)
    ][:20]
    used_ids = _evidence_ids_from_synthesis(synthesis)
    evidence_by_id = {chunk.evidence_id: chunk for chunk in evidence.evidence}
    packed_evidence = [
        {
            "evidence_id": evidence_id,
            "paper_id": evidence_by_id[evidence_id].paper_id,
            "title": evidence_by_id[evidence_id].title,
            "text": _truncate(evidence_by_id[evidence_id].text, 700),
        }
        for evidence_id in used_ids
        if evidence_id in evidence_by_id
    ][:16]
    if len(packed_evidence) < 8:
        seen = {item["evidence_id"] for item in packed_evidence}
        for chunk in evidence.evidence:
            if chunk.evidence_id in seen:
                continue
            packed_evidence.append(
                {
                    "evidence_id": chunk.evidence_id,
                    "paper_id": chunk.paper_id,
                    "title": chunk.title,
                    "text": _truncate(chunk.text, 700),
                }
            )
            if len(packed_evidence) >= 10:
                break

    payload = {
        "topic": topic,
        "reference_map": reference_map,
        "synthesis": synthesis.model_dump(),
        "evidence": packed_evidence,
    }
    return (
        "Write an academic survey draft in Markdown.\n"
        "Use ONLY the provided papers, references, synthesis, and evidence.\n"
        "Do NOT invent citations, papers, authors, years, venues, or DOIs.\n"
        "Use reference labels such as [P1], [P2] that are provided in the reference map.\n"
        "For factual paragraphs, include HTML evidence comments like:\n"
        "<!-- evidence: evidence_001, evidence_002 -->\n"
        "Include these sections: Title, Abstract, Introduction, Background and Problem Definition, "
        "Taxonomy of Existing Methods, Representative Methods, Method Comparison, "
        "Challenges and Future Directions, Conclusion, References.\n"
        f"Start the response with '# {topic}: A Survey'.\n"
        "Do not include a thinking process, analysis notes, planning notes, or scratchpad.\n"
        "Return Markdown only.\n\n"
        f"INPUT:\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def _sanitize_markdown(
    markdown: str,
    topic: str,
    papers: PaperCollection,
    evidence: EvidenceLedger,
    logger: logging.Logger | None = None,
) -> str:
    markdown = _strip_thinking_preamble(markdown)
    markdown = _ensure_title(markdown, topic)
    markdown = _normalize_heading_levels(markdown)
    valid_evidence_ids = {chunk.evidence_id for chunk in evidence.evidence}
    valid_labels = {f"P{idx}" for idx, _ in enumerate(papers.papers, start=1)}
    body_for_label_check = _body_without_references(markdown)
    labels = {f"P{match.group(1)}" for match in CITATION_LABEL_RE.finditer(body_for_label_check)}
    invalid_labels = labels - valid_labels
    if invalid_labels:
        raise ValueError(f"LLM writer output references unknown paper labels: {sorted(invalid_labels)}")

    def clean_marker(match: re.Match[str]) -> str:
        ids = [item.strip() for item in match.group(1).replace(";", ",").split(",") if item.strip()]
        valid = [evidence_id for evidence_id in ids if evidence_id in valid_evidence_ids]
        return f"<!-- evidence: {', '.join(valid)} -->" if valid else ""

    markdown = EVIDENCE_RE.sub(clean_marker, markdown).strip()
    markdown = _replace_references(markdown, papers, logger)
    return markdown


def _strip_thinking_preamble(markdown: str) -> str:
    markdown = re.sub(r"<think>.*?</think>", "", markdown, flags=re.IGNORECASE | re.DOTALL).strip()
    required_heading = re.search(
        r"^##\s+(Abstract|Introduction|Background and Problem Definition|Taxonomy of Existing Methods|Representative Methods|Method Comparison|Challenges and Future Directions|Conclusion)\s*$",
        markdown,
        flags=re.MULTILINE,
    )
    title = re.search(r"^#\s+.+$", markdown, flags=re.MULTILINE)
    if title and (not required_heading or title.start() <= required_heading.start()):
        return markdown[title.start() :].strip()
    if required_heading and _looks_like_thinking_output(markdown[: required_heading.start()]):
        return markdown[required_heading.start() :].strip()
    return markdown


def _ensure_title(markdown: str, topic: str) -> str:
    markdown = markdown.strip()
    if not markdown:
        return f"# {topic}: A Survey"
    lines = markdown.splitlines()
    first_idx = next((idx for idx, line in enumerate(lines) if line.strip()), None)
    if first_idx is None:
        return f"# {topic}: A Survey"
    first = lines[first_idx].strip()
    if re.fullmatch(r"#\s+Title\s*", first, flags=re.IGNORECASE):
        next_idx = next((idx for idx in range(first_idx + 1, len(lines)) if lines[idx].strip()), None)
        if next_idx is not None and not lines[next_idx].lstrip().startswith("#"):
            lines[first_idx] = f"# {lines[next_idx].strip()}"
            del lines[next_idx]
            return "\n".join(lines).strip()
        lines[first_idx] = f"# {topic}: A Survey"
        return "\n".join(lines).strip()
    if not first.startswith("#"):
        return f"# {topic}: A Survey\n\n{markdown}"
    return markdown


def _normalize_heading_levels(markdown: str) -> str:
    lines = markdown.splitlines()
    seen_title = False
    normalized: list[str] = []
    for line in lines:
        match = re.match(r"^#\s+(.+?)\s*$", line)
        if match:
            title = match.group(1).strip()
            if not seen_title:
                normalized.append(f"# {title}")
                seen_title = True
            else:
                normalized.append(f"## {title}")
            continue
        normalized.append(line)
    return "\n".join(normalized).strip()


def _replace_references(
    markdown: str,
    papers: PaperCollection,
    logger: logging.Logger | None = None,
) -> str:
    match = REFERENCES_RE.search(markdown)
    references = "\n".join(_format_reference(idx, paper) for idx, paper in enumerate(papers.papers, start=1))
    if not match:
        if logger:
            logger.info("LLM writer missing References; appending generated References.")
        return markdown.rstrip() + "\n\n## References\n" + references
    if logger:
        logger.info("LLM writer provided References; replacing with generated References.")
    body = markdown[: match.start()].rstrip()
    return body + "\n\n## References\n" + references


def _body_without_references(markdown: str) -> str:
    match = REFERENCES_RE.search(markdown)
    return markdown[: match.start()] if match else markdown


def _extract_valid_evidence_ids(markdown: str, evidence: EvidenceLedger) -> list[str]:
    valid = {chunk.evidence_id for chunk in evidence.evidence}
    ids: list[str] = []
    for match in EVIDENCE_RE.finditer(markdown):
        ids.extend(item.strip() for item in match.group(1).replace(";", ",").split(",") if item.strip() in valid)
    return list(dict.fromkeys(ids))


def _extract_used_paper_ids(markdown: str, papers: PaperCollection) -> list[str]:
    label_to_id = {f"P{idx}": paper.paper_id for idx, paper in enumerate(papers.papers, start=1)}
    labels = [f"P{match.group(1)}" for match in CITATION_LABEL_RE.finditer(markdown)]
    return list(dict.fromkeys(label_to_id[label] for label in labels if label in label_to_id))


def _evidence_ids_from_synthesis(synthesis: SynthesisOutput) -> list[str]:
    ids: list[str] = []
    for category in synthesis.taxonomy:
        ids.extend(category.evidence_ids)
    for item in synthesis.method_comparison:
        ids.extend(item.evidence_ids)
    for challenge in synthesis.open_challenges:
        ids.extend(challenge.evidence_ids)
    return list(dict.fromkeys(ids))


def _truncate(value: str, limit: int) -> str:
    value = " ".join((value or "").split())
    return value if len(value) <= limit else value[: limit - 3].rstrip() + "..."


def _has_second_level_heading(markdown: str) -> bool:
    return bool(re.search(r"^#{1,6}\s+\S+", markdown, flags=re.MULTILINE))


def _survey_heading_count(markdown: str) -> int:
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
    return sum(
        1
        for match in re.finditer(r"^##\s+(.+?)\s*$", markdown, flags=re.MULTILINE)
        if match.group(1).strip() in required
    )


def _looks_like_thinking_output(markdown: str) -> bool:
    sample = markdown[:5000].lower()
    indicators = [
        "thinking process",
        "analyze the request",
        "analyze the input data",
        "plan the structure",
        "drafting content",
        "constraint check",
        "mapping evidence",
    ]
    return any(indicator in sample for indicator in indicators)


def _call_llm(llm: Any, prompt: str, max_tokens: int) -> str:
    if hasattr(llm, "complete"):
        kwargs = {
            "messages": [
                {
                    "role": "system",
                    "content": "You write grounded academic Markdown only, without analysis notes.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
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
