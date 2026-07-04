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
                "evaluation, and gap-oriented queries without overloading the context."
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
        ),
        ToolSpec(
            name="survey_compact_evidence",
            description=(
                "Deduplicate and compact literature evidence records for token-efficient survey synthesis. "
                "Use after Sciverse metadata, semantic, or content reads to preserve source references while "
                "reducing repeated chunks before writing themes, controversies, and gaps."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "records": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "Evidence records from Sciverse or extracted paper content.",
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
        ),
    ]


def plan_queries(arguments: dict[str, Any]) -> dict[str, Any]:
    topic = _clean_text(arguments.get("topic") or "")
    if not topic:
        return {
            "ok": False,
            "error_type": "ValidationError",
            "message": "topic is required.",
            "retryable": False,
        }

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
        return {
            "ok": False,
            "error_type": "ValidationError",
            "message": "records must be a list.",
            "retryable": False,
        }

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


def _compact_record(record: dict[str, Any], max_chars: int) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in ["title", "year", "doi", "doc_id", "offset", "finding", "evidence", "limitation", "methodology"]:
        if key in record and record[key] is not None:
            value = record[key]
            result[key] = _truncate(value, max_chars) if isinstance(value, str) else value
    result["source_ref"] = _source_ref(record)
    return result


def _record_key(record: dict[str, Any]) -> str:
    if record.get("doi"):
        return f"doi:{str(record['doi']).lower()}"
    if record.get("doc_id") and record.get("offset") is not None:
        return f"doc:{record['doc_id']}@{record['offset']}"
    return f"title:{_clean_text(record.get('title') or '').lower()}"


def _source_ref(record: dict[str, Any]) -> str:
    if record.get("doc_id") and record.get("offset") is not None:
        return f"{record['doc_id']}@{record['offset']}"
    if record.get("doi"):
        return str(record["doi"])
    return _clean_text(record.get("title") or "unknown-source")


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
