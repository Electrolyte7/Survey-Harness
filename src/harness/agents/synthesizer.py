from __future__ import annotations

import json
import logging
import re
from typing import Any

from ..schemas import (
    ChallengeItem,
    EvidenceLedger,
    MethodComparisonItem,
    PaperCollection,
    PlanOutput,
    SynthesisOutput,
    TaxonomyCategory,
)
from ..utils.json_utils import extract_json_with_markers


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
        try:
            data = extract_json_with_markers(raw)
        except Exception as exc:
            self.logger.warning("LLM synthesis raw output could not be parsed; attempting repair: %s", exc)
            repair_prompt = _build_synthesis_repair_prompt(raw, papers, evidence)
            repaired = _call_llm(self.llm, repair_prompt, max_tokens=2200)
            try:
                data = extract_json_with_markers(repaired)
                self.logger.info("LLM synthesis repair succeeded.")
            except Exception as repair_exc:
                self.logger.warning(
                    "LLM synthesis repair failed; falling back to deterministic synthesis: %s",
                    repair_exc,
                )
                raise
        data = _normalize_synthesis_data(data)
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
                "label": f"P{idx}",
                "paper_id": paper.paper_id,
                "title": paper.title,
                "year": paper.year,
                "venue": paper.venue,
                "abstract": _truncate(paper.abstract, 500),
            }
            for idx, paper in enumerate(papers.papers[:30], start=1)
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
        "Return ONLY this format:\n\n"
        "BEGIN_JSON\n"
        "{\n"
        '  "topic": "..."\n'
        "}\n"
        "END_JSON\n\n"
        "Do not include markdown fences. Do not include explanations.\n"
        "Use only the provided paper_id and evidence_id values.\n\n"
        f"SCHEMA:\n{json.dumps(schema_hint, ensure_ascii=False, indent=2)}\n\n"
        f"INPUT:\n{json.dumps(packed, ensure_ascii=False, indent=2)}"
    )


def _build_synthesis_repair_prompt(raw_output: str, papers: PaperCollection, evidence: EvidenceLedger) -> str:
    allowed = {
        "paper_ids": [paper.paper_id for paper in papers.papers],
        "evidence_ids": [chunk.evidence_id for chunk in evidence.evidence],
    }
    return (
        "The previous answer could not be parsed as JSON.\n\n"
        "Rewrite it as one strict JSON object wrapped by BEGIN_JSON and END_JSON.\n"
        "Do not include explanations. Do not include markdown.\n"
        "Do not invent paper_id or evidence_id.\n"
        "Use only the IDs from the provided allowed lists.\n\n"
        f"ALLOWED_IDS:\n{json.dumps(allowed, ensure_ascii=False, indent=2)}\n\n"
        f"Previous answer:\n{_truncate(raw_output, 6000)}"
    )


def _pack_evidence(evidence: EvidenceLedger, max_total: int = 20, max_per_paper: int = 2) -> list[dict[str, str]]:
    counts: dict[str, int] = {}
    packed: list[dict[str, str]] = []
    for idx, chunk in enumerate(evidence.evidence, start=1):
        if counts.get(chunk.paper_id, 0) >= max_per_paper:
            continue
        packed.append(
            {
                "label": f"E{idx}",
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
    paper_aliases = _paper_aliases(papers)
    evidence_aliases = _evidence_aliases(evidence)
    return synthesis.model_copy(
        update={
            "taxonomy": [
                item.model_copy(
                    update={
                        "representative_paper_ids": _valid_ids(
                            item.representative_paper_ids, valid_paper_ids, paper_aliases
                        ),
                        "evidence_ids": _valid_ids(item.evidence_ids, valid_evidence_ids, evidence_aliases),
                    }
                )
                for item in synthesis.taxonomy
            ],
            "method_comparison": [
                item.model_copy(
                    update={
                        "representative_paper_ids": _valid_ids(
                            item.representative_paper_ids, valid_paper_ids, paper_aliases
                        ),
                        "evidence_ids": _valid_ids(item.evidence_ids, valid_evidence_ids, evidence_aliases),
                    }
                )
                for item in synthesis.method_comparison
            ],
            "open_challenges": [
                item.model_copy(
                    update={"evidence_ids": _valid_ids(item.evidence_ids, valid_evidence_ids, evidence_aliases)}
                )
                for item in synthesis.open_challenges
            ],
        }
    )


def _normalize_synthesis_data(data: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(data)
    normalized["taxonomy"] = [
        _normalize_taxonomy_item(item)
        for item in _as_list(
            _first_present(normalized, ["taxonomy", "taxonomies", "categories", "method_taxonomy"])
        )
    ]
    normalized["method_comparison"] = [
        _normalize_method_item(item)
        for item in _as_list(
            _first_present(
                normalized,
                ["method_comparison", "methodComparison", "methods", "comparison", "method_comparison_table"],
            )
        )
    ]
    normalized["open_challenges"] = [
        _normalize_challenge_item(item)
        for item in _as_list(
            _first_present(normalized, ["open_challenges", "openChallenges", "challenges", "future_directions"])
        )
    ]
    section_plan = _first_present(normalized, ["section_plan", "sectionPlan", "sections", "outline"])
    normalized["section_plan"] = [str(item) for item in _as_list(section_plan)]
    return normalized


def _normalize_taxonomy_item(item: Any) -> dict[str, Any]:
    if not isinstance(item, dict):
        return {"name": str(item), "description": "", "representative_paper_ids": [], "evidence_ids": []}
    return {
        "name": str(_first_present(item, ["name", "category", "title"]) or ""),
        "description": str(_first_present(item, ["description", "summary", "rationale"]) or ""),
        "representative_paper_ids": _as_string_list(
            _first_present(item, ["representative_paper_ids", "paper_ids", "papers", "representative_papers"])
        ),
        "evidence_ids": _as_string_list(_first_present(item, ["evidence_ids", "evidence", "supporting_evidence"])),
    }


def _normalize_method_item(item: Any) -> dict[str, Any]:
    if not isinstance(item, dict):
        return {
            "method": str(item),
            "core_idea": "",
            "strengths": [],
            "limitations": [],
            "representative_paper_ids": [],
            "evidence_ids": [],
        }
    return {
        "method": str(_first_present(item, ["method", "name", "title"]) or ""),
        "core_idea": str(_first_present(item, ["core_idea", "idea", "description", "summary"]) or ""),
        "strengths": _as_string_list(_first_present(item, ["strengths", "advantages", "pros"])),
        "limitations": _as_string_list(_first_present(item, ["limitations", "weaknesses", "cons"])),
        "representative_paper_ids": _as_string_list(
            _first_present(item, ["representative_paper_ids", "paper_ids", "papers", "representative_papers"])
        ),
        "evidence_ids": _as_string_list(_first_present(item, ["evidence_ids", "evidence", "supporting_evidence"])),
    }


def _normalize_challenge_item(item: Any) -> dict[str, Any]:
    if not isinstance(item, dict):
        return {"challenge": str(item), "description": "", "evidence_ids": []}
    return {
        "challenge": str(_first_present(item, ["challenge", "name", "title"]) or ""),
        "description": str(_first_present(item, ["description", "summary", "rationale"]) or ""),
        "evidence_ids": _as_string_list(_first_present(item, ["evidence_ids", "evidence", "supporting_evidence"])),
    }


def _first_present(data: dict[str, Any], keys: list[str]) -> Any:
    for key in keys:
        if key in data and data[key] not in (None, ""):
            return data[key]
    return None


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _as_string_list(value: Any) -> list[str]:
    result: list[str] = []
    for item in _as_list(value):
        if isinstance(item, dict):
            for key in ("paper_id", "evidence_id", "id", "label", "title", "name"):
                if key in item and item[key] not in (None, ""):
                    result.append(str(item[key]))
                    break
        elif item not in (None, ""):
            result.append(str(item))
    return result


def _paper_aliases(papers: PaperCollection) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for idx, paper in enumerate(papers.papers, start=1):
        values = {
            paper.paper_id,
            paper.title,
            str(idx),
            f"p{idx}",
            f"[p{idx}]",
            f"paper{idx}",
            f"paper_{idx}",
            f"paper_{idx:03d}",
            f"paper-{idx}",
            f"paper {idx}",
        }
        for value in values:
            aliases[_normalize_id(value)] = paper.paper_id
    return aliases


def _evidence_aliases(evidence: EvidenceLedger) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for idx, chunk in enumerate(evidence.evidence, start=1):
        values = {
            chunk.evidence_id,
            str(idx),
            f"e{idx}",
            f"[e{idx}]",
            f"evidence{idx}",
            f"evidence_{idx}",
            f"evidence_{idx:03d}",
            f"evidence-{idx}",
            f"evidence {idx}",
            f"chunk{idx}",
            f"chunk_{idx}",
        }
        for value in values:
            aliases[_normalize_id(value)] = chunk.evidence_id
    return aliases


def _valid_ids(values: list[str], allowed: set[str], aliases: dict[str, str]) -> list[str]:
    result: list[str] = []
    for value in values:
        resolved = value if value in allowed else aliases.get(_normalize_id(value))
        if resolved and resolved in allowed and resolved not in result:
            result.append(resolved)
    return result


def _normalize_id(value: Any) -> str:
    text = str(value).strip().lower()
    text = text.strip("[](){}")
    return re.sub(r"[\s_\-:]+", "", text)


def _truncate(value: str, limit: int) -> str:
    value = " ".join((value or "").split())
    return value if len(value) <= limit else value[: limit - 3].rstrip() + "..."


def _call_llm(llm: Any, prompt: str, max_tokens: int) -> str:
    if hasattr(llm, "complete"):
        kwargs = {
            "messages": [
                {"role": "system", "content": "You return strict JSON for academic survey synthesis."},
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
