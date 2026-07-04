from __future__ import annotations

import logging
from typing import Any

from ..schemas import EvidenceChunk, EvidenceLedger, Paper, PaperCollection, PlanOutput
from ..skills.adapters.sciverse import SciverseClient


class ReaderAgent:
    def __init__(self, logger: logging.Logger | None = None, force_mock: bool = False) -> None:
        self.logger = logger or logging.getLogger(__name__)
        self.force_mock = force_mock

    def read(self, plan: PlanOutput) -> tuple[PaperCollection, EvidenceLedger]:
        if not self.force_mock:
            try:
                papers, evidence = self._read_with_sciverse(plan)
                if papers.papers and evidence.evidence:
                    return papers, evidence
            except Exception as exc:
                self.logger.warning("Sciverse read failed; falling back to mock read: %s", exc)

        return self._mock_read(plan)

    def _read_with_sciverse(self, plan: PlanOutput) -> tuple[PaperCollection, EvidenceLedger]:
        client = SciverseClient()
        raw_hits: list[dict[str, Any]] = []
        for query in plan.search_queries[:4] or [plan.normalized_topic or plan.topic]:
            result = client.semantic_search({"query": query, "top_k": 5, "mode": "balanced"})
            if not result.get("ok"):
                raise RuntimeError(result.get("message") or "Sciverse search returned ok=false.")
            hits = result.get("hits") or result.get("data") or []
            if isinstance(hits, list):
                raw_hits.extend(hit for hit in hits if isinstance(hit, dict))

        papers: list[Paper] = []
        evidence: list[EvidenceChunk] = []
        paper_by_key: dict[str, str] = {}

        for hit in raw_hits:
            title = str(hit.get("title") or hit.get("paper_title") or hit.get("doc_title") or "Untitled Paper")
            key = title.casefold()
            paper_id = paper_by_key.get(key)
            if not paper_id:
                paper_id = f"sciverse_paper_{len(papers) + 1:03d}"
                paper_by_key[key] = paper_id
                papers.append(
                    Paper(
                        paper_id=paper_id,
                        title=title,
                        authors=_as_string_list(hit.get("authors")),
                        year=_as_int(hit.get("year")),
                        venue=hit.get("venue") if isinstance(hit.get("venue"), str) else None,
                        abstract=str(hit.get("abstract") or ""),
                        url=hit.get("url") if isinstance(hit.get("url"), str) else None,
                        doi=hit.get("doi") if isinstance(hit.get("doi"), str) else None,
                        source="sciverse",
                        metadata={k: v for k, v in hit.items() if k not in {"text", "chunk_text"}},
                    )
                )

            text = str(hit.get("text") or hit.get("chunk_text") or hit.get("abstract") or "").strip()
            if text:
                evidence.append(
                    EvidenceChunk(
                        evidence_id=f"evidence_{len(evidence) + 1:03d}",
                        paper_id=paper_id,
                        title=title,
                        text=text,
                        section=hit.get("section") if isinstance(hit.get("section"), str) else None,
                        source="sciverse",
                        relevance=_as_float(hit.get("score") or hit.get("relevance")),
                        metadata={"query_source": "sciverse", "raw_id": hit.get("chunk_id") or hit.get("doc_id")},
                    )
                )

        return (
            PaperCollection(topic=plan.topic, papers=_dedupe_papers(papers)),
            EvidenceLedger(topic=plan.topic, evidence=_dedupe_evidence(evidence)),
        )

    def _mock_read(self, plan: PlanOutput) -> tuple[PaperCollection, EvidenceLedger]:
        topic = plan.normalized_topic or " ".join(plan.topic.split()) or "Unknown Topic"
        templates = [
            ("Foundations of {topic}", "Introduces core problem definitions and modeling assumptions."),
            ("{topic} for Decision Making", "Studies how learned models support planning and action selection."),
            ("Latent Dynamics Models for {topic}", "Examines compact state representations and temporal prediction."),
            ("Benchmarking {topic} Agents", "Compares evaluation protocols, metrics, and reproducibility concerns."),
            ("Planning with Learned Models for {topic}", "Connects model learning with search, control, and adaptation."),
        ]
        papers = [
            Paper(
                paper_id=f"mock_paper_{idx:03d}",
                title=title.format(topic=topic),
                authors=[f"Demo Author {idx}", f"Example Researcher {idx}"],
                year=2020 + idx,
                venue="Survey-Harness Demo",
                abstract=f"{summary} This mock paper is generated for a reproducible demo on {topic}.",
                source="mock",
                metadata={"mock": True, "query": (plan.search_queries or [topic])[idx % max(1, len(plan.search_queries or [topic]))]},
            )
            for idx, (title, summary) in enumerate(templates, start=1)
        ]

        evidence_texts = [
            (
                "Background",
                "{title} frames {topic} as a pipeline where representation learning, prediction, and downstream use must be evaluated together.",
            ),
            (
                "Methods",
                "{title} emphasizes that the core method should expose explicit assumptions about state, dynamics, and uncertainty.",
            ),
            (
                "Evaluation",
                "{title} reports that robust benchmarks should test generalization, sample efficiency, and failure recovery.",
            ),
        ]
        evidence: list[EvidenceChunk] = []
        for paper in papers:
            for section, text_template in evidence_texts:
                evidence.append(
                    EvidenceChunk(
                        evidence_id=f"evidence_{len(evidence) + 1:03d}",
                        paper_id=paper.paper_id,
                        title=paper.title,
                        text=text_template.format(title=paper.title, topic=topic),
                        section=section,
                        source="mock",
                        relevance=0.82,
                        metadata={"mock": True},
                    )
                )

        return (
            PaperCollection(topic=plan.topic, papers=_dedupe_papers(papers)),
            EvidenceLedger(topic=plan.topic, evidence=_dedupe_evidence(evidence)),
        )


def _dedupe_papers(papers: list[Paper]) -> list[Paper]:
    seen: set[str] = set()
    result: list[Paper] = []
    for paper in papers:
        key = (paper.doi or paper.title).casefold()
        if key not in seen:
            seen.add(key)
            result.append(paper)
    return result


def _dedupe_evidence(evidence: list[EvidenceChunk]) -> list[EvidenceChunk]:
    seen: set[tuple[str, str]] = set()
    result: list[EvidenceChunk] = []
    for item in evidence:
        key = (item.paper_id, item.text.casefold())
        if key not in seen:
            seen.add(key)
            result.append(item)
    return [
        item.model_copy(update={"evidence_id": f"evidence_{idx:03d}"})
        for idx, item in enumerate(result, start=1)
    ]


def _as_string_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, str) and value.strip():
        return [part.strip() for part in value.split(",") if part.strip()]
    return []


def _as_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
