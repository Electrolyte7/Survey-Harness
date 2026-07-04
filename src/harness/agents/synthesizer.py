from __future__ import annotations

import logging

from ..schemas import (
    ChallengeItem,
    EvidenceLedger,
    MethodComparisonItem,
    PaperCollection,
    PlanOutput,
    SynthesisOutput,
    TaxonomyCategory,
)


class SynthesizerAgent:
    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.logger = logger or logging.getLogger(__name__)

    def synthesize(
        self,
        plan: PlanOutput,
        papers: PaperCollection,
        evidence: EvidenceLedger,
    ) -> SynthesisOutput:
        topic = plan.normalized_topic or plan.topic
        valid_paper_ids = {paper.paper_id for paper in papers.papers}
        evidence_by_paper: dict[str, list[str]] = {paper_id: [] for paper_id in valid_paper_ids}
        for chunk in evidence.evidence:
            if chunk.paper_id in valid_paper_ids:
                evidence_by_paper.setdefault(chunk.paper_id, []).append(chunk.evidence_id)

        paper_ids = [paper.paper_id for paper in papers.papers]
        categories = self._taxonomy(topic, paper_ids, evidence_by_paper)
        comparison = self._method_comparison(topic, papers, evidence_by_paper)
        challenges = self._challenges(topic, evidence)
        section_plan = plan.outline or [
            "Introduction",
            "Background and Problem Definition",
            "Taxonomy of Existing Methods",
            "Representative Methods",
            "Method Comparison",
            "Challenges and Future Directions",
            "Conclusion",
        ]

        return SynthesisOutput(
            topic=plan.topic,
            taxonomy=categories,
            method_comparison=comparison,
            open_challenges=challenges,
            section_plan=section_plan,
        )

    def _taxonomy(
        self,
        topic: str,
        paper_ids: list[str],
        evidence_by_paper: dict[str, list[str]],
    ) -> list[TaxonomyCategory]:
        names = [
            (
                "Representation and State Abstraction",
                f"Methods that define compact states or latent variables for {topic}.",
            ),
            (
                "Dynamics and Prediction",
                f"Methods that learn transition, rollout, or forecasting behavior for {topic}.",
            ),
            (
                "Planning, Control, and Evaluation",
                f"Methods that connect learned models to decisions, benchmarks, and deployment constraints.",
            ),
        ]
        categories: list[TaxonomyCategory] = []
        for idx, (name, description) in enumerate(names):
            reps = paper_ids[idx:: len(names)] or paper_ids[:1]
            evidence_ids = _first_n([eid for paper_id in reps for eid in evidence_by_paper.get(paper_id, [])], 4)
            categories.append(
                TaxonomyCategory(
                    name=name,
                    description=description,
                    representative_paper_ids=reps,
                    evidence_ids=evidence_ids,
                )
            )
        return categories

    def _method_comparison(
        self,
        topic: str,
        papers: PaperCollection,
        evidence_by_paper: dict[str, list[str]],
    ) -> list[MethodComparisonItem]:
        items: list[MethodComparisonItem] = []
        for paper in papers.papers[:5]:
            items.append(
                MethodComparisonItem(
                    method=paper.title,
                    core_idea=paper.abstract or f"A representative approach for studying {topic}.",
                    strengths=[
                        "Makes assumptions explicit",
                        "Connects modeling choices to downstream evaluation",
                    ],
                    limitations=[
                        "Requires broader validation beyond the demo corpus",
                        "May depend on benchmark design and evidence quality",
                    ],
                    representative_paper_ids=[paper.paper_id],
                    evidence_ids=_first_n(evidence_by_paper.get(paper.paper_id, []), 3),
                )
            )
        return items

    def _challenges(self, topic: str, evidence: EvidenceLedger) -> list[ChallengeItem]:
        all_evidence = [item.evidence_id for item in evidence.evidence]
        return [
            ChallengeItem(
                challenge="Evidence-grounded evaluation",
                description=f"{topic} surveys need benchmarks that separate modeling progress from dataset or simulator artifacts.",
                evidence_ids=_first_n(all_evidence[2::3] or all_evidence, 4),
            ),
            ChallengeItem(
                challenge="Generalization under distribution shift",
                description=f"Methods for {topic} should be tested on settings where dynamics, tasks, or observations change.",
                evidence_ids=_first_n(all_evidence[1::3] or all_evidence, 4),
            ),
            ChallengeItem(
                challenge="Transparent limitations and failure modes",
                description="A useful survey should expose where evidence is thin, conflicting, or tied to narrow assumptions.",
                evidence_ids=_first_n(all_evidence[::3] or all_evidence, 4),
            ),
        ]


def _first_n(values: list[str], count: int) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
        if len(result) >= count:
            break
    return result
