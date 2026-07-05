from __future__ import annotations

from typing import Any

from .types import ToolSpec


class SkillManager:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register_tool(self, tool: ToolSpec) -> None:
        self._tools[tool.name] = tool

    def openai_tools(self) -> list[dict[str, Any]]:
        return [tool.to_openai_tool() for tool in self._tools.values()]

    def has_tool(self, name: str) -> bool:
        return name in self._tools

    def execute(self, name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
        tool = self._tools.get(name)
        if tool is None:
            return {
                "ok": False,
                "error_type": "UnknownTool",
                "message": f"Tool is not registered: {name}",
                "retryable": False,
            }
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

