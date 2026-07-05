from __future__ import annotations

from src.harness.agents.planner import PlannerAgent
from src.harness.llm.mock import MockLLM
from src.harness.schemas import PlanOutput

VALID = (
    '{"topic": "T", "normalized_topic": "T", '
    '"search_queries": [], "outline": [], "writing_constraints": []}'
)
EXPECTED_OUTLINE = [
    "Introduction",
    "Survey Methodology",
    "Taxonomy of Approaches",
    "Comparative Analysis",
    "Challenges and Future Directions",
    "Conclusion",
]


def test_happy_path_with_mock():
    plan = PlannerAgent(MockLLM()).plan("World Models")
    assert isinstance(plan, PlanOutput)
    assert plan.topic == "World Models"
    assert plan.search_queries  # mock provides queries
    assert plan.outline == EXPECTED_OUTLINE


def test_fenced_and_prose_output_is_parsed():
    class FencedLLM:
        def chat(self, prompt):
            return "Sure!\n```json\n" + VALID + "\n```\nHope this helps."

    plan = PlannerAgent(FencedLLM()).plan("T")
    assert isinstance(plan, PlanOutput)
    assert plan.topic == "T"


def test_fallback_on_broken_output():
    class BrokenLLM:
        def chat(self, prompt):
            return "I cannot produce JSON right now."

    plan = PlannerAgent(BrokenLLM()).plan("Diffusion Models")
    assert isinstance(plan, PlanOutput)
    assert plan.topic == "Diffusion Models"  # topic preserved
    assert plan.outline == EXPECTED_OUTLINE
    assert any("literature-review" in c.lower() or "literature review" in c.lower() for c in plan.writing_constraints)


def test_topic_injected_when_missing():
    class NoTopicLLM:
        def chat(self, prompt):
            return '{"normalized_topic": "x", "search_queries": [], "outline": [], "writing_constraints": []}'

    plan = PlannerAgent(NoTopicLLM()).plan("My Topic")
    assert plan.topic == "My Topic"


def test_missing_list_fields_use_defaults():
    class MinimalLLM:
        def chat(self, prompt):
            return '{"topic": "T", "normalized_topic": "T"}'

    plan = PlannerAgent(MinimalLLM()).plan("T")
    assert plan.search_queries == []
    assert plan.outline == []


def test_memory_context_is_injected_into_prompt():
    class CapturingLLM:
        def __init__(self):
            self.prompts = []

        def chat(self, prompt):
            self.prompts.append(prompt)
            return VALID

    llm = CapturingLLM()
    PlannerAgent(llm).plan("T", extra_context="Relevant prior runs and memory:\n- plan: survey notes")

    assert any("Relevant prior runs and memory" in prompt for prompt in llm.prompts)
    class FlakyLLM:
        def __init__(self):
            self.calls = 0

        def chat(self, prompt):
            self.calls += 1
            return "nope" if self.calls == 1 else VALID

    llm = FlakyLLM()
    plan = PlannerAgent(llm).plan("T", max_retries=1)
    assert llm.calls == 2
    assert plan.topic == "T"


def test_none_content_falls_back_not_crashes():
    class NoneLLM:
        def chat(self, prompt):
            return None  # e.g. Intern-S2 returning content: null

    plan = PlannerAgent(NoneLLM()).plan("T")
    assert isinstance(plan, PlanOutput)  # no TypeError propagated


def test_client_exception_falls_back():
    class ExplodingLLM:
        def chat(self, prompt):
            raise RuntimeError("network down")

    plan = PlannerAgent(ExplodingLLM()).plan("T")
    assert isinstance(plan, PlanOutput)
    assert any("network down" in c for c in plan.writing_constraints)
