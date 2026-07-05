from __future__ import annotations

from src.harness.skills.adapters.survey_review import build_survey_review_tools


def test_survey_plan_queries_builds_focused_query_set() -> None:
    tools = {tool.name: tool for tool in build_survey_review_tools()}

    result = tools["survey_plan_queries"].handler(
        {
            "topic": "LLM agents for automated literature review",
            "facets": ["evidence extraction", "screening", "review generation"],
            "year_from": 2020,
            "year_to": 2026,
            "max_queries": 6,
        }
    )

    assert result["ok"] is True
    assert len(result["queries"]) == 6
    assert result["queries"][0]["intent"] == "broad_recall"
    assert "LLM agents automated literature review" in result["queries"][0]["query"]
    assert any(query["intent"] == "survey_review" for query in result["queries"])
    assert any("evidence extraction" in query["query"] for query in result["queries"])
    assert result["recommended_sciverse_tool"] == "sciverse_semantic_search"
    assert result["recommended_top_k"] == 20


def test_survey_compact_evidence_deduplicates_and_preserves_sources() -> None:
    tools = {tool.name: tool for tool in build_survey_review_tools()}
    long_evidence = "A" * 120

    result = tools["survey_compact_evidence"].handler(
        {
            "records": [
                {
                    "title": "Automated literature review with LLM agents",
                    "doi": "10.1000/agent-review",
                    "doc_id": "doc-1",
                    "offset": 128,
                    "year": 2025,
                    "finding": "Agents can reduce screening time.",
                    "evidence": long_evidence,
                },
                {
                    "title": "Automated literature review with LLM agents",
                    "doi": "10.1000/agent-review",
                    "doc_id": "doc-1",
                    "offset": 128,
                    "year": 2025,
                    "finding": "Duplicate record should be merged.",
                    "evidence": "duplicate",
                },
                {
                    "title": "Evaluation of scientific agents",
                    "doc_id": "doc-2",
                    "offset": 64,
                    "finding": "Benchmarks expose weak evidence tracking.",
                    "evidence": "Benchmark evidence.",
                },
            ],
            "max_records": 10,
            "max_chars_per_field": 40,
        }
    )

    assert result["ok"] is True
    assert result["input_records"] == 3
    assert result["deduplicated_records"] == 2
    assert result["dropped_duplicates"] == 1
    assert result["records"][0]["source_ref"] == "doc-1@128"
    assert result["records"][0]["evidence"].endswith("...")
    assert len(result["records"][0]["evidence"]) <= 43


def test_survey_build_evidence_registry_formats_citations_and_flags_unlinked_claims() -> None:
    tools = {tool.name: tool for tool in build_survey_review_tools()}

    result = tools["survey_build_evidence_registry"].handler(
        {
            "records": [
                {
                    "title": "Automated literature review agents",
                    "authors": ["Alice Smith", "Bob Lee"],
                    "year": 2025,
                    "doi": "10.1000/agents",
                    "finding": "Agents reduce screening time.",
                },
                {
                    "title": "Evidence tracking for scientific agents",
                    "authors": ["Chen Wang"],
                    "year": 2024,
                    "arxiv_id": "2401.12345v1",
                    "doc_id": "doc-2",
                    "offset": 512,
                    "finding": "Evidence provenance remains weak.",
                },
                {
                    "title": "Unlinked note",
                    "finding": "This claim lacks traceable source.",
                },
            ]
        }
    )

    assert result["ok"] is True
    assert result["registered_sources"] == 2
    assert result["unlinked_claims"] == ["This claim lacks traceable source."]
    assert result["sources"][0]["citation_key"] == "smith2025automated"
    assert "Smith and Lee (2025)" in result["sources"][0]["apa"]
    assert result["sources"][1]["source_ref"] == "doc-2@512"


def test_survey_extract_evidence_keeps_structured_claim_fields() -> None:
    tools = {tool.name: tool for tool in build_survey_review_tools()}

    result = tools["survey_extract_evidence"].handler(
        {
            "paper": {
                "title": "Automated literature review agents",
                "year": 2025,
                "doi": "10.1000/agents",
                "doc_id": "doc-1",
                "offset": 128,
            },
            "claims": [
                {
                    "finding": "Agents can reduce manual screening effort.",
                    "methodology": "interactive agent workflow",
                    "limitation": "evaluation is domain specific",
                    "evidence_quote": "review completed in hours instead of months",
                    "theme": "screening automation",
                }
            ],
        }
    )

    assert result["ok"] is True
    assert result["evidence_cards"][0]["source_ref"] == "doc-1@128"
    assert result["evidence_cards"][0]["finding"] == "Agents can reduce manual screening effort."
    assert result["evidence_cards"][0]["theme"] == "screening automation"


def test_survey_screen_records_tracks_include_exclude_reasons() -> None:
    tools = {tool.name: tool for tool in build_survey_review_tools()}

    result = tools["survey_screen_records"].handler(
        {
            "records": [
                {"title": "LLM agents for literature review", "abstract": "evidence extraction and screening"},
                {"title": "Robot navigation", "abstract": "visual navigation"},
                {"title": "LLM survey automation", "abstract": "review generation"},
            ],
            "include_keywords": ["literature review", "evidence extraction", "review generation"],
            "exclude_keywords": ["navigation"],
        }
    )

    assert result["ok"] is True
    assert result["included_count"] == 2
    assert result["excluded_count"] == 1
    assert result["excluded"][0]["reason"] == "matched_exclude_keyword:navigation"


def test_survey_synthesize_gaps_groups_consensus_conflicts_and_gaps() -> None:
    tools = {tool.name: tool for tool in build_survey_review_tools()}

    result = tools["survey_synthesize_gaps"].handler(
        {
            "evidence_cards": [
                {"theme": "screening", "finding": "Agents reduce screening time.", "source_ref": "doc-1@10"},
                {"theme": "screening", "finding": "Screening gains depend on human review.", "limitation": "small benchmark", "source_ref": "doc-2@20"},
                {"theme": "evidence", "finding": "Citation grounding is weak.", "gap": "better provenance checks", "source_ref": "doc-3@30"},
            ]
        }
    )

    assert result["ok"] is True
    assert set(result["themes"]) == {"screening", "evidence"}
    assert result["synthesis"]["screening"]["source_refs"] == ["doc-1@10", "doc-2@20"]
    assert "small benchmark" in result["synthesis"]["screening"]["limitations"]
    assert "better provenance checks" in result["synthesis"]["evidence"]["gaps"]


def test_survey_build_literature_matrix_preserves_grounded_cells_and_markdown() -> None:
    tools = {tool.name: tool for tool in build_survey_review_tools()}

    result = tools["survey_build_literature_matrix"].handler(
        {
            "records": [
                {
                    "title": "Automated literature review agents",
                    "authors": ["Alice Smith", "Bob Lee"],
                    "year": 2025,
                    "doi": "10.1000/agents",
                    "research_question": "Can agents reduce review labor?",
                    "methodology": "agent workflow with retrieval and screening",
                    "dataset": "computer science papers",
                    "finding": "Agents reduce manual screening effort.",
                    "evidence_quote": "screening completed in hours instead of months",
                    "limitation": "single-domain benchmark",
                    "relevance": "core automation evidence",
                    "use_as": "motivation",
                    "evidence_ids": ["E001", "E002"],
                },
                {
                    "title": "Evidence tracking for scientific agents",
                    "authors": ["Chen Wang"],
                    "year": 2024,
                    "arxiv_id": "2401.12345",
                    "methodology": "audit trail analysis",
                    "finding": "Citation grounding remains weak.",
                    "gap": "better provenance checks",
                    "source_ref": "doc-2@512",
                },
            ],
            "matrix_type": "literature_matrix",
            "max_rows": 5,
            "cell_max_chars": 80,
        }
    )

    assert result["ok"] is True
    assert result["matrix_type"] == "literature_matrix"
    assert result["row_count"] == 2
    assert result["columns"] == [
        "Citation",
        "Question",
        "Method",
        "Data or setting",
        "Main claim",
        "Evidence",
        "Limitation",
        "Relevance",
        "Use as",
        "Source",
    ]
    first = result["rows"][0]
    assert first["cells"]["Citation"] == "Smith and Lee (2025)"
    assert first["cells"]["Method"] == "agent workflow with retrieval and screening"
    assert first["evidence_ids"] == ["E001", "E002"]
    assert first["source_ref"] == "10.1000/agents"
    assert "| Citation | Question | Method |" in result["markdown"]
    assert "Smith and Lee (2025)" in result["markdown"]
    assert "doc-2@512" in result["markdown"]
    assert result["warnings"] == []


def test_survey_build_literature_matrix_supports_gap_and_study_presets() -> None:
    tools = {tool.name: tool for tool in build_survey_review_tools()}

    gap_result = tools["survey_build_literature_matrix"].handler(
        {
            "matrix_type": "evidence_gap_matrix",
            "records": [
                {
                    "theme": "grounding",
                    "finding": "Citation grounding is weak.",
                    "limitation": "few benchmarks",
                    "gap": "claim-level verification",
                    "source_ref": "doc-1@42",
                }
            ],
        }
    )
    study_result = tools["survey_build_literature_matrix"].handler(
        {
            "matrix_type": "study_characteristics",
            "records": [
                {
                    "title": "Clinical review automation",
                    "authors": ["Dana Kim"],
                    "year": 2023,
                    "country": "US",
                    "study_design": "retrospective study",
                    "sample": "500 records",
                    "intervention": "LLM screening assistant",
                    "outcomes": "screening accuracy",
                    "finding": "High recall with human review.",
                    "doi": "10.1000/clinical",
                }
            ],
        }
    )

    assert gap_result["columns"] == ["Theme", "Claim", "Supporting evidence", "Conflict or limitation", "Gap", "Source"]
    assert gap_result["rows"][0]["cells"]["Gap"] == "claim-level verification"
    assert study_result["columns"] == [
        "Citation",
        "Country",
        "Study design",
        "Sample or population",
        "Intervention or exposure",
        "Outcomes",
        "Key findings",
        "Source",
    ]
    assert study_result["rows"][0]["cells"]["Study design"] == "retrospective study"


def test_survey_build_literature_matrix_groups_records_and_reports_quality() -> None:
    tools = {tool.name: tool for tool in build_survey_review_tools()}

    result = tools["survey_build_literature_matrix"].handler(
        {
            "records": [
                {
                    "title": "Agentic Literature Review Systems",
                    "authors": ["Alice Smith"],
                    "year": 2025,
                    "doi": "10.1000/agentic",
                    "methodology": "retrieval agent",
                    "finding": "Search expansion improves recall.",
                    "evidence_quote": "expanded queries recovered more relevant studies",
                    "evidence_ids": ["E001"],
                },
                {
                    "title": "Agentic Literature Review Systems",
                    "authors": ["Alice Smith"],
                    "year": 2025,
                    "doi": "10.1000/agentic",
                    "limitation": "limited domain coverage",
                    "gap": "cross-domain benchmarks",
                    "evidence_ids": ["E002"],
                },
                {
                    "title": "Weakly Sourced Survey Note",
                    "finding": "Untraceable notes should be flagged.",
                },
            ],
            "matrix_type": "literature_matrix",
            "group_by": "source",
            "recommend_columns": True,
            "quality_report": True,
        }
    )

    assert result["ok"] is True
    assert result["input_records"] == 3
    assert result["grouped_records"] == 2
    assert result["row_count"] == 2
    first = result["rows"][0]
    assert first["evidence_ids"] == ["E001", "E002"]
    assert first["cells"]["Main claim"] == "Search expansion improves recall."
    assert first["cells"]["Limitation"] == "limited domain coverage"
    assert result["quality_report"]["rows_without_evidence_ids"] == [1]
    assert result["quality_report"]["missing_source_rows"] == [1]
    assert result["quality_report"]["empty_columns"]["Question"] == 1.0
    assert "Method" in result["recommended_columns"]
    assert "Question" not in result["recommended_columns"]


def test_build_survey_review_tools_exposes_only_necessary_helpers() -> None:
    tools = build_survey_review_tools()

    assert [tool.name for tool in tools] == [
        "survey_plan_queries",
        "survey_compact_evidence",
        "survey_build_evidence_registry",
        "survey_extract_evidence",
        "survey_screen_records",
        "survey_synthesize_gaps",
        "survey_build_literature_matrix",
    ]
    plan_schema = tools[0].to_openai_tool()["function"]
    assert "Sciverse" in plan_schema["description"]
    assert "Do not call Sciverse" in plan_schema["description"]
    compact_schema = tools[1].to_openai_tool()["function"]
    assert "token" in compact_schema["description"]
    assert "citations" in tools[2].to_openai_tool()["function"]["description"]
    assert "provided text" in tools[3].to_openai_tool()["function"]["description"]
    assert "inclusion" in tools[4].to_openai_tool()["function"]["description"]
    assert "candidate records" in tools[4].to_openai_tool()["function"]["description"]
    assert "comparison matrix" in tools[6].to_openai_tool()["function"]["description"]
