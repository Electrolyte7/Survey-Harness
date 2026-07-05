from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .agent_loop import AgentLoop


@dataclass(slots=True)
class ReviewTurn:
    round_index: int
    writer_text: str
    critic_text: str
    verifier_text: str
    decision: str


@dataclass(slots=True)
class ReviewResult:
    subject: str
    final_text: str
    status: str
    rounds: int
    transcript: list[ReviewTurn] = field(default_factory=list)


class BoundedReviewOrchestrator:
    def __init__(self, agent_loop: AgentLoop, max_rounds: int = 2, transcript_dir: Path | None = None) -> None:
        self.agent_loop = agent_loop
        self.max_rounds = max_rounds
        self.transcript_dir = transcript_dir
        if self.transcript_dir is not None:
            self.transcript_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        subject: str,
        draft_text: str,
        evidence_notes: str,
        stage: str = "survey",
    ) -> ReviewResult:
        current_text = draft_text
        transcript: list[ReviewTurn] = []
        decision = "revise"

        for round_index in range(1, self.max_rounds + 1):
            writer_text = self.agent_loop.run(
                user_message=(
                    f"Revise the current draft for {subject}.\n\nCurrent draft:\n{current_text}\n\n"
                    f"Evidence notes:\n{evidence_notes}\n\nReturn only the revised draft."
                ),
                system_message="You are the writer role in a bounded survey review loop.",
                stage=stage,
            )
            critic_text = self.agent_loop.run(
                user_message=(
                    f"Critique the revised draft for {subject}. Focus on structure, missing evidence, and citation support.\n\nDraft:\n{writer_text}"
                ),
                system_message="You are the critic role in a bounded survey review loop.",
                stage=stage,
            )
            verifier_text = self.agent_loop.run(
                user_message=(
                    f"Verify whether this draft for {subject} is ready to ship. Answer with APPROVE or REVISE plus a short reason.\n\nDraft:\n{writer_text}\n\nCritique:\n{critic_text}\n\nEvidence notes:\n{evidence_notes}"
                ),
                system_message="You are the verifier role in a bounded survey review loop.",
                stage=stage,
            )
            decision = _decision_from_text(verifier_text)
            transcript.append(
                ReviewTurn(
                    round_index=round_index,
                    writer_text=writer_text,
                    critic_text=critic_text,
                    verifier_text=verifier_text,
                    decision=decision,
                )
            )
            current_text = writer_text
            if decision == "approve":
                break

        result = ReviewResult(
            subject=subject,
            final_text=current_text,
            status=decision,
            rounds=len(transcript),
            transcript=transcript,
        )
        if self.transcript_dir is not None:
            self._write_transcript(subject, result)
        return result

    def _write_transcript(self, subject: str, result: ReviewResult) -> None:
        payload = {
            "subject": subject,
            "status": result.status,
            "rounds": result.rounds,
            "transcript": [asdict(turn) for turn in result.transcript],
            "final_text": result.final_text,
        }
        slug = _slugify(subject)
        path = self.transcript_dir / f"{slug}-review.json"
        path.write_text(_json_dumps(payload), encoding="utf-8")


def _decision_from_text(text: str) -> str:
    lowered = text.lower()
    if "approve" in lowered:
        return "approve"
    return "revise"


def _slugify(value: str) -> str:
    import re

    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug or "review"


def _json_dumps(payload: dict[str, Any]) -> str:
    import json

    return json.dumps(payload, indent=2, ensure_ascii=False)
