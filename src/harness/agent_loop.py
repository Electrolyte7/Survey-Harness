from __future__ import annotations

import json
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

        for _ in range(self.max_tool_rounds + 1):
            response = self.llm.complete(messages=messages, tools=self.skill_manager.openai_tools())
            if not response.tool_calls:
                return response.content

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


def _tool_call_to_message(call: Any) -> dict[str, Any]:
    return {
        "id": call.id,
        "type": "function",
        "function": {
            "name": call.name,
            "arguments": call.arguments_json,
        },
    }
