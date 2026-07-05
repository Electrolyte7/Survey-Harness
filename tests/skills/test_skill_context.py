from __future__ import annotations

from src.harness.skills.context import build_skill_context, render_skill_context
from src.harness.skills.manager import SkillManager
from src.harness.skills.types import ToolSpec


def _tool(name: str, group: str, stage_tags: tuple[str, ...], description: str) -> ToolSpec:
    return ToolSpec(
        name=name,
        description=description,
        parameters={"type": "object", "properties": {"query": {"type": "string"}}},
        handler=lambda args: {"ok": True},
        group=group,
        stage_tags=stage_tags,
    )


def test_build_skill_context_selects_stage_bundles_under_budget() -> None:
    manager = SkillManager()
    manager.register_tool(_tool("sciverse_semantic_search", "retrieval", ("retrieve",), "semantic paper retrieval"))
    manager.register_tool(_tool("arxiv_search_papers", "retrieval", ("retrieve",), "arxiv preprint retrieval"))
    manager.register_tool(_tool("survey_build_literature_matrix", "survey_review", ("synthesize",), "matrix synthesis"))

    context = build_skill_context(
        manager,
        "retrieve",
        task_text="retrieve semantic papers",
        context_chars=20000,
        max_bundles=4,
    )

    assert context["bundle_names"] == ["retrieval"]
    assert context["active_tools"] == ["sciverse_semantic_search", "arxiv_search_papers"]
    assert "survey_build_literature_matrix" not in context["active_tools"]


def test_render_skill_context_is_manifest_summary_not_full_schema_dump() -> None:
    manager = SkillManager()
    manager.register_tool(_tool("survey_plan_queries", "survey_review", ("plan",), "plan search queries"))

    rendered = render_skill_context(manager, "plan", task_text="plan")

    assert "Active stage: plan" in rendered
    assert "survey_review" in rendered
    assert "survey_plan_queries" in rendered
    assert '"properties"' not in rendered
