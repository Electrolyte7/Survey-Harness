from __future__ import annotations

import json

from src.harness.agent_loop import AgentLoop
from src.harness.llm.intern_s2 import LLMResponse, LLMToolCall
from src.harness.skills.manager import SkillManager
from src.harness.skills.types import ToolSpec


class NoToolLLM:
    def complete(self, messages, tools=None, **kwargs):
        return LLMResponse(
            content="I should call generate_research_figure.",
            tool_calls=[],
            finish_reason="stop",
            model="test",
            metadata={},
            raw={},
        )


def test_agent_loop_can_tool_call_image_skill_without_named_fallback() -> None:
    executions = []

    class ToolCallingLLM:
        def __init__(self) -> None:
            self.calls = 0

        def complete(self, messages, tools=None, **kwargs):
            self.calls += 1
            if self.calls == 1:
                assert tools is not None
                assert any(tool["function"]["name"] == "generate_research_figure" for tool in tools)
                return LLMResponse(
                    content="",
                    tool_calls=[
                        LLMToolCall(
                            id="call-1",
                            name="generate_research_figure",
                            arguments_json=json.dumps(
                                {
                                    "prompt": "draw a compact survey figure",
                                    "filename": "intro-figure.png",
                                    "size": "1024x1024",
                                }
                            ),
                            arguments={
                                "prompt": "draw a compact survey figure",
                                "filename": "intro-figure.png",
                                "size": "1024x1024",
                            },
                            raw={},
                        )
                    ],
                    finish_reason="tool_calls",
                    model="test",
                    metadata={},
                    raw={},
                )
            return LLMResponse(
                content='{"status": "ok"}',
                tool_calls=[],
                finish_reason="stop",
                model="test",
                metadata={},
                raw={},
            )

    manager = SkillManager()
    manager.register_tool(
        ToolSpec(
            name="generate_research_figure",
            description="Generate a research figure.",
            parameters={
                "type": "object",
                "properties": {
                    "prompt": {"type": "string"},
                    "filename": {"type": "string"},
                    "size": {"type": "string"},
                },
                "required": ["prompt"],
            },
            handler=lambda args: executions.append(args) or {"artifact_path": "figure.png"},
            group="visualization",
            stage_tags=("survey", "export"),
        )
    )

    loop = AgentLoop(llm=ToolCallingLLM(), skill_manager=manager, max_tool_rounds=1)

    answer = loop.run(
        "Draft a section and create a figure if helpful.",
        stage="survey",
        bundle_names=["visualization"],
        allow_named_tool_fallback=False,
    )

    assert executions == [
        {
            "prompt": "draw a compact survey figure",
            "filename": "intro-figure.png",
            "size": "1024x1024",
        }
    ]
    assert answer == '{"status": "ok"}'
