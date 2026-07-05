from __future__ import annotations

import json
import re
from typing import Any

from .skills.manager import SkillManager


class AgentLoop:
    def __init__(self, llm: Any, skill_manager: SkillManager, max_tool_rounds: int = 8) -> None:
        self.llm = llm
        self.skill_manager = skill_manager
        self.max_tool_rounds = max_tool_rounds

    def run(self, user_message: str, system_message: str | None = None) -> str:
        messages: list[dict[str, Any]] = []
        if system_message:
            messages.append({"role": "system", "content": system_message})
        messages.append({"role": "user", "content": user_message})

        saw_tool_call = False
        for _ in range(self.max_tool_rounds + 1):
            response = self.llm.complete(messages=messages, tools=self.skill_manager.openai_tools())
            if not response.tool_calls:
                fallback = None if saw_tool_call else self._maybe_execute_named_tool(user_message)
                if fallback is not None:
                    return fallback
                return response.content
            saw_tool_call = True

            messages.append(
                {
                    "role": "assistant",
                    "content": response.content,
                    "tool_calls": [call.raw or _tool_call_to_message(call) for call in response.tool_calls],
                }
            )
            for call in response.tool_calls:
                result = self.skill_manager.execute(call.name, call.arguments)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )
        raise RuntimeError(f"Agent loop exceeded max_tool_rounds={self.max_tool_rounds}")

    def _maybe_execute_named_tool(self, user_message: str) -> str | None:
        if "generate_research_figure" not in user_message:
            return None
        if not self.skill_manager.has_tool("generate_research_figure"):
            return None

        arguments: dict[str, Any] = {"prompt": user_message}
        filename = _extract_assignment(user_message, "filename", r"[A-Za-z0-9._-]+")
        if filename:
            arguments["filename"] = filename
        size = _extract_assignment(user_message, "size", r"(?:1024x1024|1024x1536|1536x1024)")
        if size:
            arguments["size"] = size
        result = self.skill_manager.execute("generate_research_figure", arguments)
        if result.get("ok"):
            return f"generate_research_figure completed: {result.get('artifact_path')}"
        return f"generate_research_figure failed: {result.get('message') or result.get('error_type')}"


def _tool_call_to_message(call: Any) -> dict[str, Any]:
    return {
        "id": call.id,
        "type": "function",
        "function": {
            "name": call.name,
            "arguments": call.arguments_json,
        },
    }


def _extract_assignment(text: str, key: str, value_pattern: str = r"[^\s,，。;；?？]+") -> str | None:
    match = re.search(rf"{re.escape(key)}\s*=\s*({value_pattern})", text)
    if not match:
        return None
    return match.group(1).strip()
