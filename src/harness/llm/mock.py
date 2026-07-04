from __future__ import annotations

import json


class MockLLM:
    def chat(self, prompt: str) -> str:
        topic = self._extract_topic(prompt)
        normalized_topic = " ".join(topic.split())
        payload = {
            "topic": topic,
            "normalized_topic": normalized_topic,
            "search_queries": [
                f"{normalized_topic} survey",
                f"{normalized_topic} methods",
                f"{normalized_topic} benchmarks",
                f"{normalized_topic} future directions",
            ],
            "outline": [
                "Introduction",
                "Background and Problem Definition",
                "Representative Methods",
                "Evaluation and Benchmarks",
                "Challenges and Future Directions",
            ],
            "writing_constraints": [
                "Do not invent citations.",
                "Every factual claim must be supported by evidence in later stages.",
                "Keep terminology consistent across sections.",
            ],
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)

    @staticmethod
    def _extract_topic(prompt: str) -> str:
        marker = "TOPIC:"
        if marker in prompt:
            return prompt.split(marker, 1)[1].strip().splitlines()[0].strip() or "Unknown Topic"
        return "Unknown Topic"
