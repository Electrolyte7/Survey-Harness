from __future__ import annotations

from typing import Any

from .manager import SkillManager


def build_skill_context(
    manager: SkillManager,
    stage: str,
    *,
    task_text: str = "",
    context_chars: int = 0,
    max_bundles: int = 4,
) -> dict[str, Any]:
    bundle_names = manager.budgeted_bundle_names(
        stage=stage,
        task_text=task_text,
        context_chars=context_chars,
        max_bundles=max_bundles,
    )
    ranked = manager.rank_bundles(stage=stage, task_text=task_text, context_chars=context_chars)
    bundle_catalog = [bundle for bundle in ranked if bundle["name"] in bundle_names]
    active_tools = [tool_name for bundle in bundle_catalog for tool_name in bundle["tool_names"]]
    return {
        "stage": stage,
        "bundle_catalog": bundle_catalog,
        "bundle_names": bundle_names,
        "active_tools": active_tools,
        "active_tool_count": len(active_tools),
        "stage_bundles": manager.stage_bundles(),
    }


def render_skill_context(
    manager: SkillManager,
    stage: str,
    *,
    task_text: str = "",
    context_chars: int = 0,
    max_bundles: int = 4,
) -> str:
    context = build_skill_context(
        manager,
        stage,
        task_text=task_text,
        context_chars=context_chars,
        max_bundles=max_bundles,
    )
    bundle_lines = []
    for bundle in context["bundle_catalog"][:6]:
        tools = ", ".join(bundle["tool_names"][:4]) or "none"
        bundle_lines.append(f"- {bundle['name']} ({bundle['tool_count']} tools): {tools}")
    active = ", ".join(context["active_tools"]) or "none"
    bundles = "\n".join(bundle_lines) if bundle_lines else "- none"
    return f"Active stage: {stage}\nSkill bundles:\n{bundles}\nActive tools: {active}\n"
