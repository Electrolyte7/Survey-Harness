from __future__ import annotations

from src.harness.agent_loop import AgentLoop
from src.harness.llm.intern_s2 import LLMResponse, LLMToolCall
from src.harness.skills.manager import SkillManager
from src.harness.skills.types import ToolSpec


class ScriptedLLM:
    def __init__(self) -> None:
        self.calls = 0
        self.messages_seen = []

    def complete(self, messages, tools=None, **kwargs):
        self.calls += 1
        self.messages_seen.append(messages)
        if self.calls == 1:
            return LLMResponse(
                content="",
                tool_calls=[
                    LLMToolCall(
                        id="call-1",
                        name="echo_tool",
                        arguments_json="{\"text\":\"hello\"}",
                        arguments={"text": "hello"},
                        raw={},
                    )
                ],
                finish_reason="tool_calls",
                model="intern-s2-preview",
                metadata={},
                raw={},
            )
        return LLMResponse(
            content="final answer",
            tool_calls=[],
            finish_reason="stop",
            model="intern-s2-preview",
            metadata={},
            raw={},
        )


def test_agent_loop_executes_tool_and_sends_tool_result_back() -> None:
    manager = SkillManager()
    manager.register_tool(
        ToolSpec(
            name="echo_tool",
            description="Echo text.",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
            handler=lambda args: {"echo": args["text"]},
            stage_tags=("survey",),
        )
    )
    llm = ScriptedLLM()
    loop = AgentLoop(llm=llm, skill_manager=manager, max_tool_rounds=3)

    assert loop.run("say hello") == "final answer"
    assert llm.calls == 2
    second_messages = llm.messages_seen[1]
    assert second_messages[-1]["role"] == "tool"
    assert second_messages[-1]["tool_call_id"] == "call-1"
    assert '"echo": "hello"' in second_messages[-1]["content"]
