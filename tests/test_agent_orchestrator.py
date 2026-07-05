from __future__ import annotations

from pathlib import Path

from src.harness.agent_orchestrator import BoundedReviewOrchestrator


class FakeAgentLoop:
    def __init__(self) -> None:
        self.verifier_calls = 0
        self.calls: list[tuple[str | None, str]] = []

    def run(self, user_message: str, system_message: str | None = None, stage: str | None = None) -> str:
        self.calls.append((system_message, stage or ""))
        if system_message and "writer role" in system_message.lower():
            return f"Draft revision {len([call for call in self.calls if call[0] and 'writer role' in call[0].lower()])}"
        if system_message and "critic role" in system_message.lower():
            return "This draft needs tighter evidence mapping."
        self.verifier_calls += 1
        return "REVISE" if self.verifier_calls == 1 else "APPROVE"


def test_bounded_review_orchestrator_stops_after_approval(tmp_path: Path) -> None:
    loop = FakeAgentLoop()
    orchestrator = BoundedReviewOrchestrator(loop, max_rounds=3, transcript_dir=tmp_path)

    result = orchestrator.run("World Models", "Initial draft", "Evidence notes", stage="survey")

    assert result.status == "approve"
    assert result.rounds == 2
    assert result.transcript[-1].decision == "approve"
    assert (tmp_path / "world-models-review.json").exists()
    assert loop.verifier_calls == 2
