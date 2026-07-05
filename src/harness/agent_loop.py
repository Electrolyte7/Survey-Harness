from __future__ import annotations

import json
from typing import Any

from .skills.manager import SkillManager


class AgentLoop:
    def __init__(self, llm: Any, skill_manager: SkillManager, max_tool_rounds: int = 8) -> None:
        self.llm = llm
        self.skill_manager = skill_manager
        self.max_tool_rounds = max_tool_rounds
        self.last_artifact_paths: list[str] = []

    def run(
        self,
        user_message: str,
        system_message: str | None = None,
        stage: str | None = None,
        bundle_names: list[str] | None = None,
    ) -> str:
        messages: list[dict[str, Any]] = []
        self.last_artifact_paths = []
        if system_message:
            messages.append({"role": "system", "content": system_message})
        messages.append({"role": "user", "content": user_message})

        selected_bundles = bundle_names
        if selected_bundles is None:
            context_chars = len(user_message) + len(system_message or "")
            selected_bundles = self.skill_manager.budgeted_bundle_names(
                stage=stage,
                task_text=user_message,
                context_chars=context_chars,
                max_bundles=4,
            )
        tools = self.skill_manager.openai_tools(stage=stage, bundle_names=selected_bundles)
        if not tools:
            tools = self.skill_manager.openai_tools(stage=stage)

        for _ in range(self.max_tool_rounds + 1):
            response = self.llm.complete(messages=messages, tools=tools)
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
                result = self.skill_manager.execute(call.name, call.arguments, stage=stage)
                artifact_path = result.get("artifact_path") if isinstance(result, dict) else None
                if isinstance(artifact_path, str) and artifact_path:
                    self.last_artifact_paths.append(artifact_path)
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
