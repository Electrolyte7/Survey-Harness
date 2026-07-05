from __future__ import annotations

import json
import re
from typing import Any

from .agents.planner import extract_json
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
        allow_named_tool_fallback: bool = True,
    ) -> str:
        messages: list[dict[str, Any]] = []
        self.last_artifact_paths = []
        if system_message:
            messages.append({"role": "system", "content": system_message})
        messages.append({"role": "user", "content": user_message})

        selected_bundle_names = self._choose_bundle_names(
            user_message=user_message,
            system_message=system_message,
            stage=stage,
            forced_bundle_names=bundle_names,
        )
        tools = self.skill_manager.openai_tools(stage=stage, bundle_names=selected_bundle_names)
        if not tools:
            tools = self.skill_manager.openai_tools(stage=stage)

        saw_tool_call = False
        for _ in range(self.max_tool_rounds + 1):
            response = self.llm.complete(messages=messages, tools=tools)
            if not response.tool_calls:
                fallback = None
                if allow_named_tool_fallback and not saw_tool_call:
                    fallback = self._maybe_execute_named_tool(user_message)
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

    def _choose_bundle_names(
        self,
        user_message: str,
        system_message: str | None,
        stage: str | None,
        forced_bundle_names: list[str] | None = None,
    ) -> list[str] | None:
        current_context_chars = len(user_message) + len(system_message or "")
        catalog = self.skill_manager.rank_bundles(stage=stage, task_text=user_message, context_chars=current_context_chars)
        if not catalog:
            return None

        if forced_bundle_names is not None:
            allowed = {bundle["name"] for bundle in catalog}
            chosen = [name for name in forced_bundle_names if name in allowed]
            return chosen or None

        bundle_names = self.skill_manager.budgeted_bundle_names(
            stage=stage,
            task_text=user_message,
            context_chars=current_context_chars,
            max_bundles=4,
        )
        catalog = [bundle for bundle in catalog if bundle["name"] in bundle_names]
        if not catalog:
            return None
        if len(catalog) == 1:
            return [catalog[0]["name"]]

        preview = json.dumps(catalog, ensure_ascii=False, indent=2)
        selection_messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You select the minimum set of skill bundles to load before a tool-using survey step. "
                    "Return JSON only with keys selected_bundles and reason. Prefer the smallest bundle set that can complete the task."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"STAGE: {stage or 'survey'}\n"
                    f"CURRENT_TASK: {user_message}\n"
                    f"CURRENT_CONTEXT_CHARS: {current_context_chars}\n"
                    f"AVAILABLE_BUNDLES_JSON:\n{preview}\n\n"
                    "Return a JSON object like {\"selected_bundles\": [\"bundle-name\"], \"reason\": \"...\"}."
                ),
            },
        ]
        if system_message:
            selection_messages.insert(0, {"role": "system", "content": system_message})

        try:
            response = self.llm.complete(messages=selection_messages, tools=None, temperature=0.0)
            payload = extract_json(response.content)
        except Exception:
            return [catalog[0]["name"]]

        selected = payload.get("selected_bundles") if isinstance(payload, dict) else None
        if not isinstance(selected, list):
            return [catalog[0]["name"]]

        allowed = {bundle["name"] for bundle in catalog}
        chosen = [name for name in selected if isinstance(name, str) and name in allowed]
        if not chosen:
            return [catalog[0]["name"]]
        return chosen[:2]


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
