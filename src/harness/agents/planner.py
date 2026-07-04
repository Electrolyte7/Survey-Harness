from __future__ import annotations

import json
import logging

from ..schemas import PlanOutput


class PlannerAgent:
    def __init__(self, llm, logger: logging.Logger | None = None) -> None:
        self.llm = llm
        self.logger = logger or logging.getLogger(__name__)

    def plan(self, topic: str) -> PlanOutput:
        prompt = self._build_prompt(topic=topic)
        self.logger.info("PlannerAgent generating plan for topic: %s", topic)
        raw_output = self.llm.chat(prompt)
        self.logger.info("PlannerAgent received raw response.")
        try:
            data = json.loads(raw_output)
        except json.JSONDecodeError as exc:
            raise ValueError(f"PlannerAgent expected strict JSON but received: {raw_output}") from exc
        return PlanOutput.model_validate(data)

    @staticmethod
    def _build_prompt(topic: str) -> str:
        return f"""You are an academic survey planning agent.
The user can provide any academic topic.
At this stage you only generate a literature survey plan.
Do not invent papers, authors, years, or DOIs.
Output must be strict JSON only.
The JSON fields must be exactly:
topic
normalized_topic
search_queries
outline
writing_constraints

TOPIC: {topic}
"""
