from __future__ import annotations

import json
import logging
from typing import Any

from .planner import extract_json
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
    def __init__(self, llm: Any | None = None, logger: logging.Logger | None = None, use_llm: bool = False) -> None:
        self.llm = llm
        self.logger = logger or logging.getLogger(__name__)
        self.use_llm = use_llm

    def synthesize(
        self,
        plan: PlanOutput,
        papers: PaperCollection,
        evidence: EvidenceLedger,
    ) -> SynthesisOutput:
        if self.use_llm and self.llm is not None:
            try:
                return self._synthesize_with_llm(plan, papers, evidence)
            except Exception as exc:
                self.logger.warning("LLM synthesis failed; falling back to deterministic synthesis: %s", exc)

        return self._deterministic_synthesis(plan, papers, evidence)

    def _deterministic_synthesis(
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

    def _synthesize_with_llm(
        self,
        plan: PlanOutput,
        papers: PaperCollection,
        evidence: EvidenceLedger,
    ) -> SynthesisOutput:
        prompt = _build_synthesis_prompt(plan, papers, evidence)
        raw = _call_llm(self.llm, prompt, max_tokens=2200)
        data = extract_json(raw)
        data.setdefault("topic", plan.topic)
        synthesis = SynthesisOutput.model_validate(data)
        sanitized = _sanitize_synthesis(synthesis, papers, evidence)
        if not sanitized.taxonomy and not sanitized.method_comparison and not sanitized.open_challenges:
            raise ValueError("LLM synthesis contained no usable items after ID validation.")
        return sanitized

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


def _build_synthesis_prompt(
    plan: PlanOutput,
    papers: PaperCollection,
    evidence: EvidenceLedger,
) -> str:
    packed = {
        "topic": plan.topic,
        "plan": {
            "normalized_topic": plan.normalized_topic,
            "search_queries": plan.search_queries[:8],
            "outline": plan.outline,
            "writing_constraints": plan.writing_constraints,
        },
        "papers": [
            {
                "paper_id": paper.paper_id,
                "title": paper.title,
                "year": paper.year,
                "venue": paper.venue,
                "abstract": _truncate(paper.abstract, 500),
            }
            for paper in papers.papers[:30]
        ],
        "evidence": _pack_evidence(evidence),
    }
    schema_hint = {
        "topic": "string",
        "taxonomy": [
            {
                "name": "string",
                "description": "string",
                "representative_paper_ids": ["existing paper_id only"],
                "evidence_ids": ["existing evidence_id only"],
            }
        ],
        "method_comparison": [
            {
                "method": "string",
                "core_idea": "string",
                "strengths": ["string"],
                "limitations": ["string"],
                "representative_paper_ids": ["existing paper_id only"],
                "evidence_ids": ["existing evidence_id only"],
            }
        ],
        "open_challenges": [
            {
                "challenge": "string",
                "description": "string",
                "evidence_ids": ["existing evidence_id only"],
            }
        ],
        "section_plan": ["string"],
    }
    return (
        "You are synthesizing an academic literature survey.\n"
        "Use ONLY the provided papers and evidence.\n"
        "Do NOT invent paper IDs, evidence IDs, authors, years, venues, DOIs, or citations.\n"
        "Every taxonomy category, method comparison item, and challenge should include supporting evidence_ids from the provided evidence list.\n"
        "Return a single strict JSON object matching the schema. Do not use markdown.\n\n"
        f"SCHEMA:\n{json.dumps(schema_hint, ensure_ascii=False, indent=2)}\n\n"
        f"INPUT:\n{json.dumps(packed, ensure_ascii=False, indent=2)}"
    )


def _pack_evidence(evidence: EvidenceLedger, max_total: int = 20, max_per_paper: int = 2) -> list[dict[str, str]]:
    counts: dict[str, int] = {}
    packed: list[dict[str, str]] = []
    for chunk in evidence.evidence:
        if counts.get(chunk.paper_id, 0) >= max_per_paper:
            continue
        packed.append(
            {
                "evidence_id": chunk.evidence_id,
                "paper_id": chunk.paper_id,
                "title": chunk.title,
                "text": _truncate(chunk.text, 700),
            }
        )
        counts[chunk.paper_id] = counts.get(chunk.paper_id, 0) + 1
        if len(packed) >= max_total:
            break
    return packed


def _sanitize_synthesis(
    synthesis: SynthesisOutput,
    papers: PaperCollection,
    evidence: EvidenceLedger,
) -> SynthesisOutput:
    valid_paper_ids = {paper.paper_id for paper in papers.papers}
    valid_evidence_ids = {chunk.evidence_id for chunk in evidence.evidence}
    return synthesis.model_copy(
        update={
            "taxonomy": [
                item.model_copy(
                    update={
                        "representative_paper_ids": _valid_ids(item.representative_paper_ids, valid_paper_ids),
                        "evidence_ids": _valid_ids(item.evidence_ids, valid_evidence_ids),
                    }
                )
                for item in synthesis.taxonomy
            ],
            "method_comparison": [
                item.model_copy(
                    update={
                        "representative_paper_ids": _valid_ids(item.representative_paper_ids, valid_paper_ids),
                        "evidence_ids": _valid_ids(item.evidence_ids, valid_evidence_ids),
                    }
                )
                for item in synthesis.method_comparison
            ],
            "open_challenges": [
                item.model_copy(update={"evidence_ids": _valid_ids(item.evidence_ids, valid_evidence_ids)})
                for item in synthesis.open_challenges
            ],
        }
    )


def _valid_ids(values: list[str], allowed: set[str]) -> list[str]:
    return [value for value in dict.fromkeys(values) if value in allowed]


def _truncate(value: str, limit: int) -> str:
    value = " ".join((value or "").split())
    return value if len(value) <= limit else value[: limit - 3].rstrip() + "..."


def _call_llm(llm: Any, prompt: str, max_tokens: int) -> str:
    if hasattr(llm, "complete"):
        response = llm.complete(
            messages=[
                {"role": "system", "content": "You return strict JSON for academic survey synthesis."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=max_tokens,
        )
        return response.content
    return llm.chat(prompt)
