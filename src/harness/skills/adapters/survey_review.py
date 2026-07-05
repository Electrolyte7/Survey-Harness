from __future__ import annotations

import re
from typing import Any

from ..types import ToolSpec


def build_survey_review_tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="survey_plan_queries",
            description=(
                "Plan compact, focused search queries for an academic literature review before using Sciverse. "
                "Use this to expand a survey topic into broad recall, review/survey, method, application, "
                "evaluation, and gap-oriented queries without overloading the context. Do not call Sciverse "
                "when the user asks only to plan queries or says not to search yet."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "description": "Literature review topic."},
                    "facets": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional subtopics, methods, applications, or evaluation dimensions.",
                    },
                    "year_from": {"type": "integer", "description": "Earliest year to include in query hints."},
                    "year_to": {"type": "integer", "description": "Latest year to include in query hints."},
                    "max_queries": {
                        "type": "integer",
                        "minimum": 3,
                        "maximum": 12,
                        "default": 8,
                        "description": "Maximum planned queries.",
                    },
                },
                "required": ["topic"],
            },
            handler=plan_queries,
            group="planning",
            stage_tags=("plan", "retrieve"),
        ),
        ToolSpec(
            name="survey_compact_evidence",
            description=(
                "Deduplicate and compact literature evidence records for token-efficient survey synthesis. "
                "Use after Sciverse metadata, semantic, arXiv, or content reads to preserve source references "
                "while reducing repeated chunks before writing themes, controversies, and gaps."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "records": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "Evidence records from retrieval or extracted paper content.",
                    },
                    "max_records": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 200,
                        "default": 50,
                        "description": "Maximum records to keep after deduplication.",
                    },
                    "max_chars_per_field": {
                        "type": "integer",
                        "minimum": 40,
                        "maximum": 2000,
                        "default": 400,
                        "description": "Maximum characters kept per text field.",
                    },
                },
                "required": ["records"],
            },
            handler=compact_evidence,
            group="synthesis",
            stage_tags=("synthesize", "repair"),
        ),
        ToolSpec(
            name="survey_build_evidence_registry",
            description=(
                "Build a lightweight citation and bibliography registry from retrieved papers and evidence cards. "
                "Use to deduplicate sources, create citation keys, format compact citations, and flag claims that "
                "lack DOI, arXiv id, doc_id@offset, or another traceable source."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "records": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "Paper metadata or evidence records from Sciverse, arXiv, MinerU, or extraction.",
                    }
                },
                "required": ["records"],
            },
            handler=build_evidence_registry,
            group="citation",
            stage_tags=("synthesize", "export", "repair"),
        ),
        ToolSpec(
            name="survey_extract_evidence",
            description=(
                "Normalize model-extracted evidence from one paper into structured evidence cards. "
                "Use with provided text, Sciverse content, arXiv metadata, or MinerU Markdown to keep findings, "
                "methods, limitations, quotes, themes, and source references aligned. Do not search when the "
                "user provides the source text directly."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "paper": {"type": "object", "description": "Source paper metadata."},
                    "claims": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "Extracted claims with finding, methodology, limitation, evidence_quote, and theme.",
                    },
                },
                "required": ["paper", "claims"],
            },
            handler=extract_evidence,
            group="extraction",
            stage_tags=("extract", "synthesize", "repair"),
        ),
        ToolSpec(
            name="survey_screen_records",
            description=(
                "Apply lightweight inclusion and exclusion screening to candidate records already provided or retrieved. "
                "Use after Sciverse or arXiv search to keep title/abstract screening decisions, reasons, "
                "and counts without running a heavy systematic-review engine. Do not plan new searches when the "
                "user asks to screen a given candidate list."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "records": {"type": "array", "items": {"type": "object"}},
                    "include_keywords": {"type": "array", "items": {"type": "string"}},
                    "exclude_keywords": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["records"],
            },
            handler=screen_records,
            group="screening",
            stage_tags=("screen", "retrieve", "repair"),
        ),
        ToolSpec(
            name="survey_synthesize_gaps",
            description=(
                "Group evidence cards into themes and draft lightweight synthesis inputs: consensus, tensions, "
                "limitations, source conflicts, and research gaps. Use before writing a survey section or planning "
                "a taxonomy/gap-map figure."
            ),
            parameters={
                "type": "object",
                "properties": {"evidence_cards": {"type": "array", "items": {"type": "object"}}},
                "required": ["evidence_cards"],
            },
            handler=synthesize_gaps,
            group="synthesis",
            stage_tags=("synthesize", "export"),
        ),
    ]


def plan_queries(arguments: dict[str, Any]) -> dict[str, Any]:
    topic = _clean_text(arguments.get("topic") or "")
    if not topic:
        return _validation_error("topic is required.")

    facets = [_clean_text(facet) for facet in arguments.get("facets") or [] if _clean_text(facet)]
    max_queries = max(3, min(int(arguments.get("max_queries") or 8), 12))
    year_hint = _year_hint(arguments)
    topic_terms = _compact_query(topic)

    candidates = [
        ("broad_recall", topic_terms),
        ("survey_review", f"{topic_terms} survey review systematic review"),
    ]
    for facet in facets:
        candidates.append(("facet", f"{topic_terms} {facet}"))
    candidates.extend(
        [
            ("methods", f"{topic_terms} methods framework pipeline"),
            ("evaluation", f"{topic_terms} benchmark evaluation metrics"),
            ("limitations_gaps", f"{topic_terms} limitations challenges research gaps"),
            ("applications", f"{topic_terms} applications case study"),
        ]
    )

    seen: set[str] = set()
    queries: list[dict[str, Any]] = []
    for intent, query in candidates:
        query = _compact_query(f"{query} {year_hint}".strip())
        key = query.lower()
        if key in seen:
            continue
        seen.add(key)
        queries.append({"intent": intent, "query": query})
        if len(queries) >= max_queries:
            break

    return {
        "ok": True,
        "topic": topic,
        "queries": queries,
        "recommended_sciverse_tool": "sciverse_semantic_search",
        "recommended_top_k": 20,
        "notes": [
            "Run multiple planned queries instead of one broad sentence.",
            "Use sciverse_search_papers for metadata breadth and sciverse_semantic_search for evidence chunks.",
            "Deduplicate by doc_id before reading content.",
        ],
    }


def compact_evidence(arguments: dict[str, Any]) -> dict[str, Any]:
    records = arguments.get("records") or []
    if not isinstance(records, list):
        return _validation_error("records must be a list.")

    max_records = max(1, min(int(arguments.get("max_records") or 50), 200))
    max_chars = max(40, min(int(arguments.get("max_chars_per_field") or 400), 2000))
    compacted: list[dict[str, Any]] = []
    seen: set[str] = set()
    dropped = 0

    for record in records:
        if not isinstance(record, dict):
            dropped += 1
            continue
        key = _record_key(record)
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        compacted.append(_compact_record(record, max_chars))
        if len(compacted) >= max_records:
            break

    return {
        "ok": True,
        "input_records": len(records),
        "deduplicated_records": len(compacted),
        "dropped_duplicates": dropped,
        "records": compacted,
    }


def build_evidence_registry(arguments: dict[str, Any]) -> dict[str, Any]:
    records = arguments.get("records") or []
    if not isinstance(records, list):
        return _validation_error("records must be a list.")

    sources: list[dict[str, Any]] = []
    unlinked_claims: list[str] = []
    seen: set[str] = set()
    for record in records:
        if not isinstance(record, dict):
            continue
        has_trace = bool(record.get("doi") or record.get("arxiv_id") or record.get("doc_id") or record.get("pdf_path"))
        if not has_trace:
            if record.get("finding"):
                unlinked_claims.append(_clean_text(record["finding"]))
            continue
        key = _record_key(record)
        if key in seen:
            continue
        seen.add(key)
        sources.append(
            {
                "citation_key": _citation_key(record),
                "title": _clean_text(record.get("title") or "Untitled"),
                "authors": record.get("authors") or [],
                "year": record.get("year"),
                "doi": record.get("doi"),
                "arxiv_id": record.get("arxiv_id"),
                "source_ref": _source_ref(record),
                "apa": _apa_citation(record),
            }
        )
    return {"ok": True, "registered_sources": len(sources), "sources": sources, "unlinked_claims": unlinked_claims}


def extract_evidence(arguments: dict[str, Any]) -> dict[str, Any]:
    paper = arguments.get("paper") or {}
    claims = arguments.get("claims") or []
    if not isinstance(paper, dict):
        return _validation_error("paper must be an object.")
    if not isinstance(claims, list):
        return _validation_error("claims must be a list.")

    cards = []
    for claim in claims:
        if not isinstance(claim, dict):
            continue
        card = {
            "title": paper.get("title"),
            "year": paper.get("year") or paper.get("published"),
            "doi": paper.get("doi"),
            "arxiv_id": paper.get("arxiv_id"),
            "doc_id": paper.get("doc_id"),
            "offset": paper.get("offset"),
            "source_ref": _source_ref(paper),
        }
        for key in ["theme", "research_question", "methodology", "dataset", "finding", "limitation", "evidence_quote", "gap"]:
            if claim.get(key):
                card[key] = _clean_text(claim[key])
        cards.append(card)
    return {"ok": True, "evidence_cards": cards, "count": len(cards)}


def screen_records(arguments: dict[str, Any]) -> dict[str, Any]:
    records = arguments.get("records") or []
    if not isinstance(records, list):
        return _validation_error("records must be a list.")
    include_keywords = [_clean_text(item).lower() for item in arguments.get("include_keywords") or []]
    exclude_keywords = [_clean_text(item).lower() for item in arguments.get("exclude_keywords") or []]
    included = []
    excluded = []
    for record in records:
        if not isinstance(record, dict):
            continue
        text = _record_text(record)
        exclude = _first_keyword_match(text, exclude_keywords)
        if exclude:
            excluded.append({"record": record, "reason": f"matched_exclude_keyword:{exclude}"})
            continue
        include = _first_keyword_match(text, include_keywords)
        if include_keywords and not include:
            excluded.append({"record": record, "reason": "missing_include_keyword"})
            continue
        included.append({"record": record, "reason": f"matched_include_keyword:{include}" if include else "no_include_filter"})
    return {
        "ok": True,
        "included_count": len(included),
        "excluded_count": len(excluded),
        "included": included,
        "excluded": excluded,
    }


def synthesize_gaps(arguments: dict[str, Any]) -> dict[str, Any]:
    cards = arguments.get("evidence_cards") or []
    if not isinstance(cards, list):
        return _validation_error("evidence_cards must be a list.")
    synthesis: dict[str, dict[str, Any]] = {}
    for card in cards:
        if not isinstance(card, dict):
            continue
        theme = _clean_text(card.get("theme") or "general")
        bucket = synthesis.setdefault(
            theme,
            {"findings": [], "limitations": [], "gaps": [], "source_refs": [], "tensions": []},
        )
        if card.get("finding"):
            bucket["findings"].append(_clean_text(card["finding"]))
        if card.get("limitation"):
            bucket["limitations"].append(_clean_text(card["limitation"]))
        if card.get("gap"):
            bucket["gaps"].append(_clean_text(card["gap"]))
        if card.get("source_ref"):
            bucket["source_refs"].append(_clean_text(card["source_ref"]))
        if card.get("conflict") or card.get("tension"):
            bucket["tensions"].append(_clean_text(card.get("conflict") or card.get("tension")))
    for bucket in synthesis.values():
        for key in bucket:
            bucket[key] = _dedupe(bucket[key])
    return {"ok": True, "themes": list(synthesis.keys()), "synthesis": synthesis}


def _compact_record(record: dict[str, Any], max_chars: int) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in [
        "title",
        "year",
        "doi",
        "arxiv_id",
        "doc_id",
        "offset",
        "finding",
        "evidence",
        "limitation",
        "methodology",
        "theme",
    ]:
        if key in record and record[key] is not None:
            value = record[key]
            result[key] = _truncate(value, max_chars) if isinstance(value, str) else value
    result["source_ref"] = _source_ref(record)
    return result


def _record_key(record: dict[str, Any]) -> str:
    if record.get("doi"):
        return f"doi:{str(record['doi']).lower()}"
    if record.get("arxiv_id"):
        return f"arxiv:{str(record['arxiv_id']).lower()}"
    if record.get("doc_id") and record.get("offset") is not None:
        return f"doc:{record['doc_id']}@{record['offset']}"
    return f"title:{_clean_text(record.get('title') or '').lower()}"


def _source_ref(record: dict[str, Any]) -> str:
    if record.get("doc_id") and record.get("offset") is not None:
        return f"{record['doc_id']}@{record['offset']}"
    if record.get("doi"):
        return str(record["doi"])
    if record.get("arxiv_id"):
        return f"arxiv:{record['arxiv_id']}"
    if record.get("pdf_path"):
        return str(record["pdf_path"])
    return _clean_text(record.get("title") or "unknown-source")


def _citation_key(record: dict[str, Any]) -> str:
    authors = record.get("authors") or []
    first_author = authors[0] if authors else record.get("title") or "source"
    surname = _clean_text(first_author).split()[-1].lower()
    year = str(record.get("year") or "nd")
    title_word = re.sub(r"[^a-z0-9]+", "", _clean_text(record.get("title") or "source").split()[0].lower())
    return f"{surname}{year}{title_word}"


def _apa_citation(record: dict[str, Any]) -> str:
    authors = record.get("authors") or []
    author_text = _format_authors(authors)
    year = record.get("year") or "n.d."
    title = _clean_text(record.get("title") or "Untitled")
    suffix = record.get("doi") or (f"arXiv:{record['arxiv_id']}" if record.get("arxiv_id") else _source_ref(record))
    return f"{author_text} ({year}). {title}. {suffix}"


def _format_authors(authors: list[Any]) -> str:
    names = [_clean_text(author) for author in authors if _clean_text(author)]
    if not names:
        return "Unknown author"
    surnames = [name.split()[-1] for name in names]
    if len(surnames) == 1:
        return surnames[0]
    if len(surnames) == 2:
        return f"{surnames[0]} and {surnames[1]}"
    return f"{surnames[0]} et al."


def _record_text(record: dict[str, Any]) -> str:
    return " ".join(_clean_text(record.get(key) or "").lower() for key in ["title", "abstract", "summary", "keywords"])


def _first_keyword_match(text: str, keywords: list[str]) -> str:
    for keyword in keywords:
        if keyword and keyword in text:
            return keyword
    return ""


def _dedupe(values: list[str]) -> list[str]:
    seen = set()
    result = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _truncate(value: Any, max_chars: int) -> str:
    text = _clean_text(value)
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "..."


def _clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value)).strip()


def _compact_query(value: str) -> str:
    stopwords = {"for", "the", "a", "an", "of", "and"}
    tokens = [token for token in _clean_text(value).split() if token.lower() not in stopwords]
    return " ".join(tokens[:18])


def _year_hint(arguments: dict[str, Any]) -> str:
    year_from = arguments.get("year_from")
    year_to = arguments.get("year_to")
    if year_from and year_to:
        return f"{year_from} {year_to}"
    if year_from:
        return f"since {year_from}"
    if year_to:
        return f"before {year_to}"
    return ""


def _validation_error(message: str) -> dict[str, Any]:
    return {"ok": False, "error_type": "ValidationError", "message": message, "retryable": False}
