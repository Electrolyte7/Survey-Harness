from __future__ import annotations

import json
import logging
import re

from ..schemas import PlanOutput


def extract_json(text) -> dict:
    """Best-effort extraction of a JSON object from a raw LLM reply.

    Handles plain JSON, ```json fenced blocks, JSON embedded in prose, and
    non-string / empty input. Raises ValueError when nothing parseable is found
    (json.JSONDecodeError is a subclass of ValueError).
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Expected a non-empty string response, got: {text!r}")

    s = text.strip()

    # Unwrap a single ```json ... ``` / ``` ... ``` fenced block.
    fenced = re.match(r"^```[a-zA-Z0-9]*\s*(.*?)\s*```$", s, re.DOTALL)
    if fenced:
        s = fenced.group(1).strip()

    # Fast path: the whole reply is already valid JSON.
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass

    # Fallback: grab the outermost { ... } span and try that.
    start, end = s.find("{"), s.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(s[start : end + 1])

    raise ValueError("No JSON object found in LLM response.")


class PlannerAgent:
    def __init__(self, llm, logger: logging.Logger | None = None) -> None:
        self.llm = llm
        self.logger = logger or logging.getLogger(__name__)

    def plan(self, topic: str, max_retries: int = 1) -> PlanOutput:
        """Return a PlanOutput for ``topic``.

        Robust to messy model output: unwraps markdown fences / surrounding
        prose, retries once with a stricter prompt, and falls back to a safe
        default plan so the pipeline never crashes on bad or empty JSON.
        Always returns a valid PlanOutput.
        """
        self.logger.info("PlannerAgent generating plan for topic: %s", topic)

        last_error: Exception | None = None
        for attempt in range(max_retries + 1):
            prompt = self._build_prompt(topic=topic, retry=attempt > 0)
            try:
                raw_output = self.llm.chat(prompt)
                data = extract_json(raw_output)
                # Guarantee the topic is always present and sensible.
                data.setdefault("topic", topic)
                data.setdefault("normalized_topic", " ".join(topic.split()))
                plan = PlanOutput.model_validate(data)
                self.logger.info("PlannerAgent parsed a valid plan (attempt %d).", attempt + 1)
                return plan
            except Exception as exc:  # parse / validation / transport errors
                last_error = exc
                self.logger.warning("PlannerAgent attempt %d failed: %s", attempt + 1, exc)

        self.logger.error(
            "PlannerAgent could not parse a valid plan; using fallback. Last error: %s",
            last_error,
        )
        return self._fallback_plan(topic=topic, error=last_error)

    def _fallback_plan(self, topic: str, error: Exception | None) -> PlanOutput:
        """A safe, generic plan used when the LLM output can't be parsed.

        Keeps the pipeline moving and records why the fallback was taken inside
        ``writing_constraints`` (so the schema/contract is unchanged).
        """
        normalized = " ".join(topic.split())
        return PlanOutput(
            topic=topic,
            normalized_topic=normalized,
            search_queries=[
                f"{normalized} survey",
                f"{normalized} methods",
                f"{normalized} benchmarks",
                f"{normalized} future directions",
            ],
            outline=[
                "Introduction",
                "Background and Problem Definition",
                "Representative Methods",
                "Evaluation and Benchmarks",
                "Challenges and Future Directions",
            ],
            writing_constraints=[
                "Do not invent citations.",
                "Every factual claim must be supported by evidence in later stages.",
                "Keep terminology consistent across sections.",
                f"[fallback] Default plan used because the planner could not parse the model output: {error}",
            ],
        )

    @staticmethod
    def _build_prompt(topic: str, retry: bool = False) -> str:
        retry_note = ""
        if retry:
            retry_note = (
                "\nYour previous reply could not be parsed as JSON. "
                "Reply with the JSON object ONLY — no markdown code fences, no prose.\n"
            )
        return f"""You are an academic survey planning agent.
The user can provide any academic topic.
At this stage you only generate a literature survey plan.
Do not invent papers, authors, years, or DOIs.

Output a single JSON object ONLY. Do NOT wrap it in markdown code fences. Do NOT add any text before or after the JSON.
The JSON fields must be exactly:
topic
normalized_topic
search_queries
outline
writing_constraints
{retry_note}
TOPIC: {topic}
"""
