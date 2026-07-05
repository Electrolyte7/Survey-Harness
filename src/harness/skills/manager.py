from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

from ..schemas import SkillManifest, SkillManifestEntry
from .types import ToolSpec

SUPPORTED_STAGE_TAGS = {
    "plan",
    "discover",
    "retrieve",
    "parse",
    "extract",
    "screen",
    "cards",
    "taxonomy",
    "synthesize",
    "figures",
    "write",
    "verify",
    "overview",
    "render",
    "judge",
    "export",
    "repair",
    "survey",
}


class SkillRegistrationError(ValueError):
    pass


class SkillContractError(RuntimeError):
    pass


class SkillManager:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self._usage: dict[str, int] = {}

    def register_tool(self, tool: ToolSpec, *, replace: bool = False) -> None:
        self._validate_tool_spec(tool)
        if tool.name in self._tools and not replace:
            existing = self._tools[tool.name]
            raise SkillRegistrationError(
                f"Duplicate tool registration: {tool.name} "
                f"(existing group={existing.group!r}, new group={tool.group!r})"
            )
        self._tools[tool.name] = tool
        self._usage.setdefault(tool.name, 0)

    def validate_contract(self, required_tools: Iterable[str]) -> None:
        missing = sorted(set(required_tools) - set(self._tools))
        if missing:
            raise SkillContractError(f"Missing required skills: {', '.join(missing)}")

    def registered_tools(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def bundle_catalog(self, stage: str | None = None) -> list[dict[str, Any]]:
        bundles: dict[str, list[ToolSpec]] = defaultdict(list)
        for tool in self._iter_tools(stage):
            bundles[tool.group or "core"].append(tool)

        catalog: list[dict[str, Any]] = []
        for name in sorted(bundles):
            tools = bundles[name]
            descriptions = [tool.description.strip() for tool in tools if tool.description.strip()]
            catalog.append(
                {
                    "name": name,
                    "tool_names": [tool.name for tool in tools],
                    "tool_count": len(tools),
                    "stage_tags": sorted({tag for tool in tools for tag in tool.stage_tags}),
                    "summary": descriptions[0] if descriptions else "",
                    "description_tokens": sum(len(desc.split()) for desc in descriptions),
                    "schema_chars": sum(len(str(tool.parameters)) for tool in tools),
                }
            )
        return catalog

    def bundle_names(self, stage: str | None = None) -> list[str]:
        return [bundle["name"] for bundle in self.bundle_catalog(stage)]

    def rank_bundles(
        self, stage: str | None = None, task_text: str = "", context_chars: int = 0
    ) -> list[dict[str, Any]]:
        ranked = []
        task_tokens = self._tokenize_task(task_text)
        for bundle in self.bundle_catalog(stage):
            bundle = dict(bundle)
            bundle["estimated_tokens"] = (
                bundle["description_tokens"] + max(1, bundle["schema_chars"] // 4)
            )
            bundle["match_score"] = self._bundle_match_score(bundle, task_tokens, context_chars)
            ranked.append(bundle)
        ranked.sort(
            key=lambda item: (
                item["match_score"],
                -item["estimated_tokens"],
                item["tool_count"],
            ),
            reverse=True,
        )
        return ranked

    def budgeted_bundle_names(
        self,
        stage: str | None = None,
        task_text: str = "",
        context_chars: int = 0,
        max_bundles: int = 4,
    ) -> list[str]:
        ranked = self.rank_bundles(
            stage=stage, task_text=task_text, context_chars=context_chars
        )
        if context_chars > 18000:
            max_bundles = min(max_bundles, 1)
        elif context_chars > 12000:
            max_bundles = min(max_bundles, 2)
        elif context_chars > 8000:
            max_bundles = min(max_bundles, 3)
        return [bundle["name"] for bundle in ranked[: max(1, max_bundles)]]

    def has_tool(self, name: str) -> bool:
        return name in self._tools

    def tool_names(self, stage: str | None = None) -> list[str]:
        return [tool.name for tool in self._iter_tools(stage)]

    def openai_tools(
        self, stage: str | None = None, bundle_names: Iterable[str] | None = None
    ) -> list[dict[str, Any]]:
        allowed_bundles = set(bundle_names) if bundle_names is not None else None
        return [
            tool.to_openai_tool()
            for tool in self._iter_tools(stage)
            if allowed_bundles is None or tool.group in allowed_bundles
        ]

    def execute(
        self, name: str, arguments: dict[str, Any] | None, stage: str | None = None
    ) -> dict[str, Any]:
        tool = self._tools.get(name)
        if tool is None:
            return {
                "ok": False,
                "error_type": "UnknownTool",
                "message": f"Tool is not registered: {name}",
                "retryable": False,
            }
        if not tool.enabled:
            return {
                "ok": False,
                "error_type": "DisabledTool",
                "message": f"Tool is disabled: {name}",
                "retryable": False,
            }
        if stage is not None and not self._allows_stage(tool, stage):
            return {
                "ok": False,
                "error_type": "StageMismatch",
                "message": f"Tool '{name}' is not enabled for stage '{stage}'",
                "retryable": False,
            }

        self._usage[name] = self._usage.get(name, 0) + 1
        try:
            result = tool.handler(arguments or {})
        except Exception as exc:  # pragma: no cover - defensive guard for tool boundaries
            return {
                "ok": False,
                "error_type": exc.__class__.__name__,
                "message": str(exc),
                "retryable": False,
            }
        if "ok" not in result:
            result = {"ok": True, **result}
        return result

    def manifest(self, run_id: str, active_stage: str) -> SkillManifest:
        entries = [
            SkillManifestEntry(
                name=tool.name,
                description=tool.description,
                version=tool.version,
                group=tool.group,
                stage_tags=list(tool.stage_tags),
                enabled=tool.enabled,
                call_count=self._usage.get(tool.name, 0),
            )
            for tool in self.registered_tools()
        ]
        return SkillManifest(
            run_id=run_id,
            active_stage=active_stage,
            stages=self.stage_bundles(),
            bundles=self.bundle_catalog(active_stage),
            entries=entries,
        )

    def stage_bundles(self) -> dict[str, list[str]]:
        stages: dict[str, list[str]] = {"survey": []}
        for tool in self._tools.values():
            if tool.enabled:
                stages["survey"].append(tool.name)
            for stage in tool.stage_tags:
                stages.setdefault(stage, [])
                if tool.enabled and tool.name not in stages[stage]:
                    stages[stage].append(tool.name)
        return stages

    def _iter_tools(self, stage: str | None = None):
        for tool in self._tools.values():
            if tool.enabled and self._allows_stage(tool, stage):
                yield tool

    @staticmethod
    def _allows_stage(tool: ToolSpec, stage: str | None) -> bool:
        if stage is None or stage == "survey":
            return True
        return stage in tool.stage_tags

    @staticmethod
    def _validate_tool_spec(tool: ToolSpec) -> None:
        if not tool.name.strip():
            raise SkillRegistrationError("Tool name cannot be empty.")
        if not tool.stage_tags:
            raise SkillRegistrationError(f"Tool '{tool.name}' must declare at least one stage tag.")
        invalid = sorted({tag for tag in tool.stage_tags if tag not in SUPPORTED_STAGE_TAGS})
        if invalid:
            raise SkillRegistrationError(
                f"Tool '{tool.name}' has unsupported stage tags: {', '.join(invalid)}"
            )

    @staticmethod
    def _tokenize_task(task_text: str) -> list[str]:
        return [
            token
            for token in re.findall(r"[a-z0-9]+", task_text.lower())
            if len(token) > 1
        ]

    @staticmethod
    def _bundle_match_score(
        bundle: dict[str, Any], task_tokens: list[str], context_chars: int
    ) -> float:
        bundle_text = " ".join(
            [
                bundle.get("name", ""),
                bundle.get("summary", ""),
                " ".join(bundle.get("tool_names", [])),
                " ".join(bundle.get("stage_tags", [])),
            ]
        ).lower()
        score = 0.0
        for token in task_tokens:
            if token in bundle_text:
                score += 2.5
            elif any(token in part for part in bundle_text.split()):
                score += 0.5
        score += min(bundle.get("tool_count", 0), 3) * 0.25
        score -= bundle.get("estimated_tokens", 0) / 4000.0
        score -= bundle.get("schema_chars", 0) / 25000.0
        if context_chars > 12000 and bundle.get("tool_count", 0) > 3:
            score -= 1.0
        return score
