from __future__ import annotations

from src.harness.skills.manager import SkillManager
from src.harness.skills.registry import build_default_skill_manager
from src.harness.skills.types import ToolSpec


def test_default_skill_manager_includes_mineru_and_sciverse_tools() -> None:
    manager = build_default_skill_manager()
    names = {tool["function"]["name"] for tool in manager.openai_tools()}

    assert "mineru_parse_url" in names
    assert "mineru_get_result" in names
    assert "sciverse_semantic_search" in names
    assert "sciverse_read_content" in names
    assert "arxiv_search_papers" in names
    assert "survey_build_literature_matrix" in names
    assert "generate_research_figure" in names


def test_stage_filtered_openai_tools_preserves_default_all_tools() -> None:
    manager = SkillManager()
    manager.register_tool(
        ToolSpec(
            name="plan_tool",
            description="Plan survey queries.",
            parameters={"type": "object", "properties": {}},
            handler=lambda args: {"ok": True},
            group="survey_review",
            stage_tags=("plan", "retrieve"),
        )
    )
    manager.register_tool(
        ToolSpec(
            name="parse_tool",
            description="Parse full-text documents.",
            parameters={"type": "object", "properties": {}},
            handler=lambda args: {"ok": True},
            group="document_parse",
            stage_tags=("parse",),
        )
    )

    assert {tool["function"]["name"] for tool in manager.openai_tools()} == {"plan_tool", "parse_tool"}
    assert {tool["function"]["name"] for tool in manager.openai_tools(stage="plan")} == {"plan_tool"}
    assert {tool["function"]["name"] for tool in manager.openai_tools(stage="parse")} == {"parse_tool"}


def test_skill_manager_budgeted_bundles_and_manifest_track_usage() -> None:
    manager = SkillManager()
    manager.register_tool(
        ToolSpec(
            name="sciverse_semantic_search",
            description="Retrieve semantic literature evidence.",
            parameters={"type": "object", "properties": {"query": {"type": "string"}}},
            handler=lambda args: {"items": []},
            group="retrieval",
            stage_tags=("retrieve",),
        )
    )
    manager.register_tool(
        ToolSpec(
            name="survey_build_literature_matrix",
            description="Build a grounded literature matrix.",
            parameters={"type": "object", "properties": {"records": {"type": "array"}}},
            handler=lambda args: {"rows": []},
            group="survey_review",
            stage_tags=("synthesize", "export"),
        )
    )

    assert manager.budgeted_bundle_names(stage="retrieve", task_text="retrieve papers") == ["retrieval"]
    assert manager.execute("sciverse_semantic_search", {"query": "world models"}, stage="retrieve")["ok"] is True

    manifest = manager.manifest(run_id="run-1", active_stage="retrieve")
    assert manifest.active_stage == "retrieve"
    assert manifest.stages["retrieve"] == ["sciverse_semantic_search"]
    entry = next(item for item in manifest.entries if item.name == "sciverse_semantic_search")
    assert entry.group == "retrieval"
    assert entry.call_count == 1


def test_skill_manager_rejects_stage_mismatch() -> None:
    manager = SkillManager()
    manager.register_tool(
        ToolSpec(
            name="parse_tool",
            description="Parse document.",
            parameters={"type": "object", "properties": {}},
            handler=lambda args: {"ok": True},
            group="document_parse",
            stage_tags=("parse",),
        )
    )

    result = manager.execute("parse_tool", {}, stage="synthesize")

    assert result["ok"] is False
    assert result["error_type"] == "StageMismatch"
