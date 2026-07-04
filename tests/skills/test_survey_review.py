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


def test_build_survey_review_tools_exposes_only_necessary_helpers() -> None:
    tools = build_survey_review_tools()

    assert [tool.name for tool in tools] == ["survey_plan_queries", "survey_compact_evidence"]
    plan_schema = tools[0].to_openai_tool()["function"]
    assert "Sciverse" in plan_schema["description"]
    compact_schema = tools[1].to_openai_tool()["function"]
    assert "token" in compact_schema["description"]
