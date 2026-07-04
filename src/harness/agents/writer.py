from __future__ import annotations

import logging

from ..schemas import EvidenceLedger, Paper, PaperCollection, SynthesisOutput, SurveyDraft


class WriterAgent:
    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.logger = logger or logging.getLogger(__name__)

    def write(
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


def _format_reference(idx: int, paper: Paper) -> str:
    year = paper.year if paper.year is not None else "n.d."
    source = f"; source: {paper.source}"
    venue = f"; {paper.venue}" if paper.venue else ""
    authors = ", ".join(paper.authors) if paper.authors else "Unknown authors"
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
