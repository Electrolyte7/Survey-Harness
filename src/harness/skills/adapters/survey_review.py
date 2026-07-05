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
            group="survey_review",
            stage_tags=("plan", "retrieve"),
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
            group="survey_review",
            stage_tags=("extract", "synthesize"),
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
            group="survey_review",
            stage_tags=("extract", "synthesize", "export"),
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
            group="survey_review",
            stage_tags=("extract",),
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
            group="survey_review",
            stage_tags=("screen", "retrieve"),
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
            group="survey_review",
            stage_tags=("synthesize",),
        ),
        ToolSpec(
            name="survey_build_literature_matrix",
            description=(
                "Build a grounded comparison matrix or large review table from paper metadata and evidence cards. "
                "Use when a literature review needs a paper aggregation table, study characteristics table, "
                "method comparison table, citation table, or evidence-gap matrix with source references preserved."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "records": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "Paper records or evidence cards with title, authors, year, methods, findings, limitations, source_ref, and evidence_ids.",
                    },
                    "matrix_type": {
                        "type": "string",
                        "enum": [
                            "literature_matrix",
                            "study_characteristics",
                            "method_comparison",
                            "benchmark_matrix",
                            "evidence_gap_matrix",
                            "citation_table",
                        ],
                        "default": "literature_matrix",
                        "description": "Table preset to build.",
                    },
                    "columns": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional custom output columns. Use preset columns when omitted.",
                    },
                    "max_rows": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 200,
                        "default": 80,
                        "description": "Maximum rows to keep.",
                    },
                    "cell_max_chars": {
                        "type": "integer",
                        "minimum": 20,
                        "maximum": 1000,
                        "default": 160,
                        "description": "Maximum characters per table cell.",
                    },
                    "group_by": {
                        "type": "string",
                        "enum": ["none", "source", "title", "doi", "arxiv_id", "doc_id"],
                        "default": "none",
                        "description": "Optionally merge multiple evidence cards into one paper/source row.",
                    },
                    "recommend_columns": {
                        "type": "boolean",
                        "default": False,
                        "description": "Return columns with useful field coverage and omit mostly empty columns.",
                    },
                    "quality_report": {
                        "type": "boolean",
                        "default": True,
                        "description": "Return table quality diagnostics for missing sources, evidence ids, and empty columns.",
                    },
                },
                "required": ["records"],
            },
            handler=build_literature_matrix,
            group="survey_review",
            stage_tags=("synthesize", "export"),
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
        source_ref = _source_ref(record)
        has_trace = bool(record.get("doi") or record.get("arxiv_id") or record.get("doc_id") or record.get("pdf_path"))
        if not has_trace:
            if record.get("finding"):
                unlinked_claims.append(_clean_text(record["finding"]))
            continue
        key = _record_key(record)
        if key in seen:
            continue
        seen.add(key)
        citation_key = _citation_key(record)
        sources.append(
            {
                "citation_key": citation_key,
                "title": _clean_text(record.get("title") or "Untitled"),
                "authors": record.get("authors") or [],
                "year": record.get("year"),
                "doi": record.get("doi"),
                "arxiv_id": record.get("arxiv_id"),
                "source_ref": source_ref,
                "apa": _apa_citation(record),
            }
        )
    return {
        "ok": True,
        "registered_sources": len(sources),
        "sources": sources,
        "unlinked_claims": unlinked_claims,
    }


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


def build_literature_matrix(arguments: dict[str, Any]) -> dict[str, Any]:
    records = arguments.get("records") or []
    if not isinstance(records, list):
        return _validation_error("records must be a list.")

    matrix_type = _clean_text(arguments.get("matrix_type") or "literature_matrix")
    columns = [_clean_text(column) for column in arguments.get("columns") or [] if _clean_text(column)]
    columns = columns or _matrix_columns(matrix_type)
    quality_columns = list(columns)
    max_rows = max(1, min(int(arguments.get("max_rows") or 80), 200))
    cell_max_chars = max(20, min(int(arguments.get("cell_max_chars") or 160), 1000))
    group_by = _clean_text(arguments.get("group_by") or "none")
    grouped_records = _group_matrix_records(records, group_by)
    if arguments.get("recommend_columns"):
        recommended_columns = _recommend_columns(columns, grouped_records)
        if recommended_columns:
            columns = recommended_columns
    else:
        recommended_columns = _recommend_columns(columns, grouped_records)

    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    for record in grouped_records:
        if not isinstance(record, dict):
            continue
        row = _matrix_row(record, columns, cell_max_chars)
        if _is_missing_source(row["source_ref"]):
            warnings.append(f"missing_source:{row['cells'].get('Citation') or row['cells'].get('Title') or len(rows) + 1}")
        rows.append(row)
        if len(rows) >= max_rows:
            break

    return {
        "ok": True,
        "matrix_type": matrix_type,
        "input_records": len(records),
        "grouped_records": len(grouped_records),
        "columns": columns,
        "recommended_columns": recommended_columns,
        "row_count": len(rows),
        "rows": rows,
        "markdown": _matrix_markdown(columns, rows),
        "warnings": warnings,
        "quality_report": _matrix_quality_report(quality_columns, rows) if arguments.get("quality_report", True) else {},
        "notes": [
            "Cells are compacted from provided records only.",
            "Keep evidence_ids and source_ref with each row before writing survey claims.",
        ],
    }


def _matrix_columns(matrix_type: str) -> list[str]:
    presets = {
        "literature_matrix": [
            "Citation",
            "Source Ref",
            "Evidence IDs",
            "Domain",
            "Model family",
            "Representation",
            "Task or benchmark",
            "Training paradigm",
            "Key contribution",
            "Limitation",
            "Use in review",
        ],
        "study_characteristics": [
            "Citation",
            "Country",
            "Study design",
            "Sample or population",
            "Intervention or exposure",
            "Outcomes",
            "Key findings",
            "Source",
        ],
        "method_comparison": [
            "Citation",
            "Source Ref",
            "Evidence IDs",
            "Model family",
            "Representation",
            "Task or domain",
            "Training paradigm",
            "Metrics",
            "Key findings",
            "Limitation",
        ],
        "benchmark_matrix": [
            "Citation",
            "Source Ref",
            "Evidence IDs",
            "Task or domain",
            "Benchmark or dataset",
            "Metrics",
            "Evaluation protocol",
            "Key findings",
            "Limitation",
        ],
        "evidence_gap_matrix": [
            "Theme",
            "Claim",
            "Supporting evidence",
            "Conflict or limitation",
            "Gap",
            "Source Ref",
            "Evidence IDs",
        ],
        "citation_table": [
            "Citation",
            "Title",
            "Authors",
            "Year",
            "DOI or arXiv",
            "Source Ref",
            "Evidence IDs",
        ],
    }
    return presets.get(matrix_type, presets["literature_matrix"])


def _group_matrix_records(records: list[Any], group_by: str) -> list[dict[str, Any]]:
    valid_records = [record for record in records if isinstance(record, dict)]
    if group_by in {"", "none"}:
        return valid_records

    grouped: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for record in valid_records:
        key = _group_key(record, group_by)
        if key not in grouped:
            grouped[key] = dict(record)
            order.append(key)
            continue
        grouped[key] = _merge_matrix_record(grouped[key], record)
    return [grouped[key] for key in order]


def _group_key(record: dict[str, Any], group_by: str) -> str:
    if group_by == "source":
        return _record_key(record)
    if group_by in {"title", "doi", "arxiv_id", "doc_id"}:
        value = _clean_text(record.get(group_by) or "")
        if value:
            return f"{group_by}:{value.lower()}"
    return _record_key(record)


def _merge_matrix_record(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    merged = dict(left)
    for key, value in right.items():
        if value is None or value == "":
            continue
        if key in {"evidence_ids", "citations"}:
            merged[key] = _dedupe(_normalize_evidence_ids(merged.get(key)) + _normalize_evidence_ids(value))
            continue
        if key == "authors":
            merged[key] = _merge_list(merged.get(key), value)
            continue
        if key not in merged or merged[key] in {None, ""}:
            merged[key] = value
            continue
        if key in {"finding", "evidence_quote", "evidence", "limitation", "gap", "conflict", "tension"}:
            merged[key] = _join_unique_text([merged[key], value])
    return merged


def _merge_list(left: Any, right: Any) -> list[Any]:
    values: list[Any] = []
    for item in [left, right]:
        if isinstance(item, list):
            values.extend(item)
        elif item:
            values.append(item)
    seen = set()
    merged = []
    for value in values:
        key = _clean_text(value)
        if key and key not in seen:
            seen.add(key)
            merged.append(value)
    return merged


def _join_unique_text(values: list[Any]) -> str:
    return "; ".join(_dedupe([_clean_text(value) for value in values if _clean_text(value)]))


def _recommend_columns(columns: list[str], records: list[dict[str, Any]]) -> list[str]:
    if not records:
        return columns
    recommended = []
    for column in columns:
        if column in {"Citation", "Source"}:
            recommended.append(column)
            continue
        filled = sum(1 for record in records if _matrix_cell(record, column))
        if filled / len(records) >= 0.5:
            recommended.append(column)
    return recommended or columns


def _matrix_row(record: dict[str, Any], columns: list[str], cell_max_chars: int) -> dict[str, Any]:
    cells = {column: _truncate(_matrix_cell(record, column), cell_max_chars) for column in columns}
    evidence_ids = _normalize_evidence_ids(record.get("evidence_ids") or record.get("citations"))
    source_ref = _clean_text(record.get("source_ref") or _source_ref(record))
    return {
        "cells": cells,
        "evidence_ids": evidence_ids,
        "source_ref": source_ref,
    }


def _matrix_quality_report(columns: list[str], rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "missing_source_rows": [],
            "rows_without_evidence_ids": [],
            "empty_columns": {column: 0 for column in columns},
            "overlong_cells": [],
            "blocking_issues": ["No matrix rows were produced."],
            "repair_actions": ["Add paper/evidence records before using this matrix in the final survey."],
        }
    empty_columns = {}
    overlong_cells = []
    for column in columns:
        empty = 0
        for index, row in enumerate(rows):
            value = _clean_text((row.get("cells") or {}).get(column) or "")
            if not value:
                empty += 1
            if len(value) > 240:
                overlong_cells.append({"row": index, "column": column, "chars": len(value)})
        empty_columns[column] = empty / len(rows)
    missing_source_rows = [
        index for index, row in enumerate(rows) if _is_missing_source(_clean_text(row.get("source_ref") or ""))
    ]
    rows_without_evidence_ids = [
        index for index, row in enumerate(rows) if not row.get("evidence_ids")
    ]
    blocking_issues = []
    if missing_source_rows:
        blocking_issues.append(f"{len(missing_source_rows)} rows lack traceable source_ref.")
    if rows_without_evidence_ids:
        blocking_issues.append(f"{len(rows_without_evidence_ids)} rows lack evidence_ids.")
    sparse_columns = [column for column, ratio in empty_columns.items() if ratio >= 0.8 and column not in {"Source Ref", "Evidence IDs"}]
    advisory_issues = []
    if sparse_columns:
        advisory_issues.append("Sparse analytical columns: " + ", ".join(sparse_columns) + ".")
    repair_actions = []
    if missing_source_rows or rows_without_evidence_ids:
        repair_actions.append("Add source_ref and evidence_ids before using this matrix in the final survey.")
    if sparse_columns:
        repair_actions.append("Retrieve or extract missing analytical fields, or switch to a narrower matrix_type.")
    if not repair_actions:
        repair_actions.append("Matrix is usable for survey drafting; keep source_ref and evidence_ids visible.")
    return {
        "missing_source_rows": missing_source_rows,
        "rows_without_evidence_ids": rows_without_evidence_ids,
        "empty_columns": empty_columns,
        "overlong_cells": overlong_cells,
        "blocking_issues": blocking_issues,
        "advisory_issues": advisory_issues,
        "repair_actions": repair_actions,
    }


def _is_missing_source(value: str) -> bool:
    return value in {"", "unknown-source"} or value.startswith("Weakly Sourced") or value.startswith("Untitled")


def _matrix_cell(record: dict[str, Any], column: str) -> str:
    evidence_ids = _normalize_evidence_ids(record.get("evidence_ids") or record.get("citations"))
    mapping = {
        "Citation": _short_citation(record),
        "Title": _clean_text(record.get("title") or ""),
        "Authors": ", ".join(_clean_text(author) for author in record.get("authors") or [] if _clean_text(author)),
        "Year": _clean_text(record.get("year") or record.get("published") or ""),
        "Source Ref": _clean_text(record.get("source_ref") or _source_ref(record)),
        "Evidence IDs": "; ".join(evidence_ids),
        "Question": _clean_text(record.get("research_question") or record.get("question") or ""),
        "Method": _clean_text(record.get("methodology") or record.get("method") or record.get("approach") or ""),
        "Model family": _clean_text(record.get("model_family") or record.get("method_family") or record.get("method") or record.get("approach") or ""),
        "Representation": _clean_text(record.get("representation") or record.get("state_representation") or record.get("prediction_target") or ""),
        "Training paradigm": _clean_text(record.get("training_paradigm") or record.get("training_objective") or record.get("supervision") or ""),
        "Data or setting": _clean_text(record.get("dataset") or record.get("data") or record.get("setting") or record.get("domain") or ""),
        "Domain": _clean_text(record.get("domain") or record.get("task") or record.get("setting") or ""),
        "Task or benchmark": _clean_text(record.get("benchmark") or record.get("dataset") or record.get("task") or record.get("evaluation") or ""),
        "Benchmark or dataset": _clean_text(record.get("benchmark") or record.get("dataset") or record.get("data") or ""),
        "Evaluation protocol": _clean_text(record.get("evaluation_protocol") or record.get("evaluation") or record.get("protocol") or ""),
        "Main claim": _clean_text(record.get("finding") or record.get("main_claim") or record.get("summary") or ""),
        "Key contribution": _clean_text(record.get("contribution") or record.get("finding") or record.get("main_claim") or record.get("summary") or ""),
        "Evidence": _clean_text(record.get("evidence_quote") or record.get("evidence") or record.get("quote") or ""),
        "Limitation": _clean_text(record.get("limitation") or record.get("limitations") or ""),
        "Relevance": _clean_text(record.get("relevance") or ""),
        "Use as": _clean_text(record.get("use_as") or record.get("role") or ""),
        "Use in review": _clean_text(record.get("use_in_review") or record.get("use_as") or record.get("role") or ""),
        "Source": _clean_text(record.get("source_ref") or _source_ref(record)),
        "Country": _clean_text(record.get("country") or ""),
        "Study design": _clean_text(record.get("study_design") or record.get("design") or record.get("methodology") or ""),
        "Sample or population": _clean_text(record.get("sample") or record.get("population") or record.get("participants") or ""),
        "Intervention or exposure": _clean_text(record.get("intervention") or record.get("exposure") or record.get("methodology") or ""),
        "Outcomes": _clean_text(record.get("outcomes") or record.get("metrics") or ""),
        "Key findings": _clean_text(record.get("finding") or record.get("key_findings") or ""),
        "Task or domain": _clean_text(record.get("task") or record.get("domain") or record.get("dataset") or ""),
        "Metrics": _clean_text(record.get("metrics") or record.get("evaluation") or ""),
        "Theme": _clean_text(record.get("theme") or ""),
        "Claim": _clean_text(record.get("finding") or record.get("claim") or ""),
        "Supporting evidence": _clean_text(record.get("evidence_quote") or record.get("evidence") or record.get("quote") or record.get("finding") or ""),
        "Conflict or limitation": _clean_text(record.get("conflict") or record.get("tension") or record.get("limitation") or ""),
        "Gap": _clean_text(record.get("gap") or ""),
        "DOI or arXiv": _clean_text(record.get("doi") or (f"arXiv:{record['arxiv_id']}" if record.get("arxiv_id") else "")),
    }
    return mapping.get(column, _clean_text(record.get(_snake(column)) or ""))


def _short_citation(record: dict[str, Any]) -> str:
    authors = record.get("authors") or []
    author_text = _format_authors(authors)
    year = record.get("year") or record.get("published") or "n.d."
    if author_text == "Unknown author":
        title = _clean_text(record.get("title") or "Untitled")
        return f"{title} ({year})"
    return f"{author_text} ({year})"


def _normalize_evidence_ids(value: Any) -> list[str]:
    if not value:
        return []
    if isinstance(value, list):
        return [_clean_text(item) for item in value if _clean_text(item)]
    return [_clean_text(value)]


def _matrix_markdown(columns: list[str], rows: list[dict[str, Any]]) -> str:
    header = "| " + " | ".join(_escape_markdown_cell(column) for column in columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    body = []
    for row in rows:
        cells = row.get("cells") or {}
        body.append("| " + " | ".join(_escape_markdown_cell(cells.get(column, "")) for column in columns) + " |")
    return "\n".join([header, separator, *body])


def _escape_markdown_cell(value: Any) -> str:
    return _clean_text(value).replace("|", "\\|")


def _snake(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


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
    return "unknown-source"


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
    return " ".join(
        _clean_text(record.get(key) or "").lower()
        for key in ["title", "abstract", "summary", "keywords"]
    )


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
