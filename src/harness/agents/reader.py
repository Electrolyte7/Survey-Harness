from __future__ import annotations

import logging
import re
from typing import Any

from ..schemas import EvidenceChunk, EvidenceLedger, Paper, PaperCollection, PlanOutput
from ..skills.adapters.sciverse import SciverseClient


class ReaderAgent:
    def __init__(
        self,
        logger: logging.Logger | None = None,
        force_mock: bool = False,
        sciverse_client: SciverseClient | None = None,
    ) -> None:
        self.logger = logger or logging.getLogger(__name__)
        self.force_mock = force_mock
        self.sciverse_client = sciverse_client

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
        client = self.sciverse_client or SciverseClient()
        raw_hits: list[dict[str, Any]] = []
        for query in plan.search_queries[:4] or [plan.normalized_topic or plan.topic]:
            result = client.semantic_search({"query": query, "top_k": 5, "mode": "balanced"})
            if not result.get("ok"):
                raise RuntimeError(result.get("message") or "Sciverse search returned ok=false.")
            raw_hits.extend(_extract_hits(result))

        papers: list[Paper] = []
        evidence: list[EvidenceChunk] = []
        paper_by_key: dict[str, str] = {}
        paper_index_by_id: dict[str, int] = {}

        for hit in raw_hits:
            paper = _paper_from_hit(hit, f"sciverse_paper_{len(papers) + 1:03d}")
            keys = _paper_keys(paper)
            paper_id = next((paper_by_key[key] for key in keys if key in paper_by_key), None)
            if not paper_id:
                paper_id = paper.paper_id
                papers.append(paper)
                paper_index_by_id[paper_id] = len(papers) - 1
            else:
                paper = paper.model_copy(update={"paper_id": paper_id})
                papers[paper_index_by_id[paper_id]] = _merge_paper(papers[paper_index_by_id[paper_id]], paper)

            for key in _paper_keys(paper):
                paper_by_key.setdefault(key, paper_id)

            text = _first_text(
                hit,
                ["text", "chunk_text", "content", "snippet", "abstract", "summary", "description"],
            )
            if text:
                evidence.append(
                    EvidenceChunk(
                        evidence_id=f"evidence_{len(evidence) + 1:03d}",
                        paper_id=paper_id,
                        title=paper.title,
                        text=text,
                        section=_first_str(hit, ["section", "section_title", "heading"]),
                        source="sciverse",
                        relevance=_as_float(hit.get("score") or hit.get("relevance")),
                        metadata={
                            "query_source": "sciverse",
                            "raw_id": hit.get("chunk_id") or hit.get("doc_id") or hit.get("id"),
                            "raw": hit,
                        },
                    )
                )

        valid_paper_ids = {paper.paper_id for paper in papers}
        return (
            PaperCollection(topic=plan.topic, papers=papers),
            EvidenceLedger(
                topic=plan.topic,
                evidence=_dedupe_evidence([item for item in evidence if item.paper_id in valid_paper_ids]),
            ),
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
    seen: dict[str, Paper] = {}
    result: list[Paper] = []
    for paper in papers:
        keys = _paper_keys(paper)
        existing = next((seen[key] for key in keys if key in seen), None)
        if existing is None:
            for key in keys:
                seen[key] = paper
            result.append(paper)
        else:
            merged = _merge_paper(existing, paper)
            idx = result.index(existing)
            result[idx] = merged
            for key in _paper_keys(merged):
                seen[key] = merged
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
        names: list[str] = []
        for item in value:
            if isinstance(item, dict):
                name = item.get("name") or item.get("full_name") or item.get("display_name")
                if name:
                    names.append(str(name).strip())
            else:
                name = _decode_author_value(item)
                if name:
                    names.append(name)
        return list(dict.fromkeys(name for name in names if name))
    if isinstance(value, str) and value.strip():
        return [part.strip() for part in re.split(r";|,\s+(?=[A-Z])", value) if part.strip()]
    return []


def _as_int(value: Any) -> int | None:
    if isinstance(value, str):
        match = re.search(r"\b(19|20)\d{2}\b", value)
        if match:
            return int(match.group(0))
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _extract_hits(result: dict[str, Any]) -> list[dict[str, Any]]:
    candidates = [
        result.get("hits"),
        result.get("data"),
        result.get("results"),
        result.get("papers"),
        result.get("items"),
        _nested_get(result, ["data", "hits"]),
        _nested_get(result, ["data", "results"]),
    ]
    for candidate in candidates:
        if isinstance(candidate, list):
            return [item for item in candidate if isinstance(item, dict)]
    return []


def _paper_from_hit(hit: dict[str, Any], paper_id: str) -> Paper:
    title = _first_str(
        hit,
        ["title", "paper_title", "doc_title", "document_title", "name", "metadata.title"],
    ) or "Untitled Paper"
    doi = _normalize_doi(_first_str(hit, ["doi", "DOI", "metadata.doi", "metadata.DOI"]))
    url = _first_str(
        hit,
        ["url", "pdf_url", "landing_page", "external_url", "metadata.url", "metadata.pdf_url"],
    )
    if not url and doi:
        url = f"https://doi.org/{doi}"
    abstract = _first_text(hit, ["abstract", "summary", "description", "metadata.abstract"])
    authors = _first_authors(hit)
    year = _first_year(hit)
    venue = _first_str(
        hit,
        [
            "venue",
            "journal",
            "conference",
            "source_title",
            "publication",
            "metadata.venue",
            "metadata.journal",
            "metadata.source_title",
        ],
    )
    return Paper(
        paper_id=paper_id,
        title=title,
        authors=authors,
        year=year,
        venue=venue,
        abstract=abstract,
        url=url,
        doi=doi,
        source="sciverse",
        metadata={"raw": hit},
    )


def _first_authors(hit: dict[str, Any]) -> list[str]:
    for key in ["authors", "author", "creator", "creators", "metadata.authors", "metadata.author"]:
        value = _get_field(hit, key)
        authors = _as_string_list(value)
        if authors:
            return authors
    return []


def _first_year(hit: dict[str, Any]) -> int | None:
    for key in [
        "year",
        "publication_year",
        "published_year",
        "date",
        "published_at",
        "publication_date",
        "metadata.year",
        "metadata.publication_year",
        "metadata.published_at",
    ]:
        year = _as_int(_get_field(hit, key))
        if year is not None:
            return year
    return None


def _first_str(hit: dict[str, Any], keys: list[str]) -> str | None:
    for key in keys:
        value = _get_field(hit, key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if value is not None and not isinstance(value, (dict, list)):
            return str(value).strip()
    return None


def _first_text(hit: dict[str, Any], keys: list[str]) -> str:
    value = _first_str(hit, keys)
    return value.strip() if value else ""


def _get_field(hit: dict[str, Any], key: str) -> Any:
    if "." in key:
        return _nested_get(hit, key.split("."))
    return hit.get(key)


def _nested_get(data: dict[str, Any], path: list[str]) -> Any:
    current: Any = data
    for part in path:
        if not isinstance(current, dict):
            return None
        current = current.get(part)
    return current


def _normalize_doi(value: str | None) -> str | None:
    if not value:
        return None
    doi = value.strip()
    doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi, flags=re.IGNORECASE)
    doi = doi.removeprefix("doi:").strip()
    return doi or None


def _normalize_title(value: str) -> str:
    return re.sub(r"\W+", " ", value.casefold()).strip()


def _paper_keys(paper: Paper) -> list[str]:
    keys: list[str] = []
    if paper.doi:
        keys.append(f"doi:{paper.doi.casefold()}")
    if paper.title:
        keys.append(f"title:{_normalize_title(paper.title)}")
    if paper.url:
        keys.append(f"url:{paper.url.casefold().rstrip('/')}")
    return [key for key in keys if not key.endswith(":")]


def _merge_paper(existing: Paper, candidate: Paper) -> Paper:
    metadata = dict(existing.metadata)
    raws = metadata.get("raw_items")
    if not isinstance(raws, list):
        raws = [metadata.get("raw")] if metadata.get("raw") is not None else []
    if candidate.metadata.get("raw") is not None:
        raws.append(candidate.metadata["raw"])
    metadata["raw_items"] = raws
    metadata.setdefault("raw", existing.metadata.get("raw") or candidate.metadata.get("raw"))
    return existing.model_copy(
        update={
            "authors": existing.authors or candidate.authors,
            "year": existing.year if existing.year is not None else candidate.year,
            "venue": existing.venue or candidate.venue,
            "abstract": existing.abstract or candidate.abstract,
            "url": existing.url or candidate.url,
            "doi": existing.doi or candidate.doi,
            "metadata": metadata,
        }
    )


def _decode_author_value(value: Any) -> str:
    if isinstance(value, list) and value and all(isinstance(item, int) for item in value):
        try:
            return bytes(value).decode("utf-8").strip()
        except ValueError:
            return " ".join(str(item) for item in value)
    if isinstance(value, list):
        decoded = [_decode_author_value(item) for item in value]
        return ", ".join(item for item in decoded if item)
    return str(value).strip() if value else ""
