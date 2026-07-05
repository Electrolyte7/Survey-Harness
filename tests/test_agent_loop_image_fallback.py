from __future__ import annotations

from src.harness.agent_loop import AgentLoop
from src.harness.llm.intern_s2 import LLMResponse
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


def test_agent_loop_directly_executes_named_image_tool_when_model_does_not_emit_tool_call() -> None:
    executions = []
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
            stage_tags=("export",),
        )
    )
    loop = AgentLoop(llm=NoToolLLM(), skill_manager=manager, max_tool_rounds=1)

    answer = loop.run(
        "请务必调用 generate_research_figure，生成科研示意图。filename=agent.png，size=1024x1024。"
    )

    assert executions == [
        {
            "prompt": "请务必调用 generate_research_figure，生成科研示意图。filename=agent.png，size=1024x1024。",
            "filename": "agent.png",
            "size": "1024x1024",
        }
    ]
    assert "figure.png" in answer
