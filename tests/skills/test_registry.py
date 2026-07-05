from __future__ import annotations

import pytest

from src.harness.skills.manager import SkillManager
from src.harness.skills.registry import build_default_skill_manager
from src.harness.skills.types import ToolSpec


def _tool(name: str, *, stage_tags: tuple[str, ...] = ("survey",)) -> ToolSpec:
    return ToolSpec(
        name=name,
        description=f"Test tool {name}",
        parameters={"type": "object", "properties": {}},
        handler=lambda args: {"ok": True, "tool": name},
        group="test",
        stage_tags=stage_tags,
    )


def test_default_skill_manager_includes_mineru_sciverse_and_image_tools() -> None:
    manager = build_default_skill_manager()
    names = {tool["function"]["name"] for tool in manager.openai_tools()}

    assert "mineru_parse_url" in names
    assert "mineru_get_result" in names
    assert "sciverse_semantic_search" in names
    assert "sciverse_read_content" in names
    assert "arxiv_search_papers" in names
    assert "arxiv_download_pdf" in names
    assert "survey_plan_queries" in names
    assert "survey_build_evidence_registry" in names
    assert "survey_synthesize_gaps" in names
    assert "generate_research_figure" in names


def test_stage_filtering_and_manifest_export() -> None:
    manager = build_default_skill_manager()

    survey_names = {tool["function"]["name"] for tool in manager.openai_tools(stage="survey")}
    plan_names = {tool["function"]["name"] for tool in manager.openai_tools(stage="plan")}
    retrieve_names = {tool["function"]["name"] for tool in manager.openai_tools(stage="retrieve")}
    parse_names = {tool["function"]["name"] for tool in manager.openai_tools(stage="parse")}
    extract_names = {tool["function"]["name"] for tool in manager.openai_tools(stage="extract")}
    screen_names = {tool["function"]["name"] for tool in manager.openai_tools(stage="screen")}
    synthesize_names = {tool["function"]["name"] for tool in manager.openai_tools(stage="synthesize")}
    export_names = {tool["function"]["name"] for tool in manager.openai_tools(stage="export")}

    assert "generate_research_figure" in survey_names
    assert "generate_research_figure" in export_names
    assert "survey_plan_queries" in plan_names
    assert "sciverse_semantic_search" in retrieve_names
    assert "arxiv_search_papers" in retrieve_names
    assert "survey_plan_queries" in retrieve_names
    assert "survey_screen_records" in retrieve_names
    assert "mineru_parse_url" not in retrieve_names
    assert "mineru_parse_url" in parse_names
    assert "arxiv_download_pdf" in parse_names
    assert "sciverse_search_papers" not in parse_names
    assert "survey_extract_evidence" in extract_names
    assert "survey_screen_records" in screen_names
    assert "survey_synthesize_gaps" in synthesize_names
    assert "survey_build_evidence_registry" in export_names

    manifest = manager.manifest(run_id="run-1", active_stage="survey")
    assert manifest.run_id == "run-1"
    assert manifest.active_stage == "survey"
    assert manifest.stages["plan"]
    assert manifest.stages["retrieve"]
    assert manifest.stages["export"]
    assert manifest.bundles
    assert any(bundle["name"] for bundle in manifest.bundles)


def test_skill_manager_rejects_duplicate_names_and_invalid_stage_tags() -> None:
    manager = SkillManager()
    manager.register_tool(_tool("demo_tool", stage_tags=("plan",)))

    with pytest.raises(Exception, match="Duplicate tool registration"):
        manager.register_tool(_tool("demo_tool", stage_tags=("plan",)))

    with pytest.raises(Exception, match="unsupported stage tags"):
        manager.register_tool(_tool("invalid_stage_tool", stage_tags=("bogus",)))


def test_bundle_budgeting_prefers_short_lists_under_pressure() -> None:
    manager = build_default_skill_manager()

    names = manager.budgeted_bundle_names(stage="export", task_text="generate a research figure", context_chars=20000, max_bundles=4)

    assert len(names) == 1
    assert names[0] == "visualization"


