"""Offline, deterministic stand-in for the Intern-S2 LLM.

It is *prompt-aware*: it reads the STAGE marker and the evidence/paper blocks the
agents render, and returns grounded JSON that cites real evidence_ids from the
prompt. This lets the whole pipeline run with no API keys and keeps tests
deterministic, while producing a report whose citations actually resolve.
"""
from __future__ import annotations

import json
import re

from ..schemas import (
    CARD_FIELD_BY_CLAIM_TYPE as _FIELD_BY_TYPE,
    CARD_GROUNDED_FIELDS as _GROUNDED_FIELDS,
)
from ..utils.prompt_format import (
    parse_evidence_block,
    parse_marker,
    parse_paper_lines,
    parse_stage,
)
from ..utils.text import lexical_status

# Keyword buckets for a plausible offline taxonomy.
_BUCKETS: list[tuple[str, list[str]]] = [
    ("Model-Based RL World Models", ["world model", "dreamer", "diverse domains", "imagin"]),
    ("Planning-Centric World Models", ["planning", "muzero", "atari, go", "tree"]),
    ("Latent / Scalable Control World Models", ["continuous control", "td-mpc", "latent", "robust"]),
    ("Generative Video World Simulators", ["video", "sora", "genie", "generative", "interactive", "simulator"]),
    ("Foundation World Models", ["foundation", "cosmos", "physical ai", "platform"]),
]
_CORE_IDEA_LINE = re.compile(r"^\[(?P<id>[^\]]+)\]\s*(?P<idea>.+)$")


class MockLLM:
    def chat(self, prompt: str) -> str:
        stage = parse_stage(prompt)
        if stage == "cards":
            return self._cards(prompt)
        if stage == "taxonomy":
            return self._taxonomy(prompt)
        if stage == "write":
            return self._write(prompt)
        if stage == "verify":
            return self._verify(prompt)
        if stage == "relevance":
            return self._relevance(prompt)
        return self._plan(prompt)

    # --- plan (unchanged behavior; planner prompts carry no STAGE marker) ---

    def _plan(self, prompt: str) -> str:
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

    # --- cards --------------------------------------------------------------

    def _cards(self, prompt: str) -> str:
        paper_id = parse_marker(prompt, "PAPER_ID")
        title = parse_marker(prompt, "TITLE")
        evs = parse_evidence_block(prompt)
        fields: dict[str, str] = {}
        for e in evs:
            field = _FIELD_BY_TYPE.get(e["claim_type"])
            if field and not fields.get(field):
                fields[field] = e["text"]
        if not fields.get("core_idea"):
            fields["core_idea"] = fields.get("method") or fields.get("task") or (
                evs[0]["text"] if evs else ""
            )
        insufficient = [f for f in _GROUNDED_FIELDS if not fields.get(f)]
        card = {
            "paper_id": paper_id,
            "title": title,
            **fields,
            "evidence_ids": [e["evidence_id"] for e in evs],
            "insufficient_evidence": insufficient,
        }
        return json.dumps({"card": card}, ensure_ascii=False)

    # --- taxonomy -----------------------------------------------------------

    def _taxonomy(self, prompt: str) -> str:
        topic = parse_marker(prompt, "TOPIC") or "Survey"
        papers = parse_paper_lines(prompt)
        core_ideas = self._parse_core_ideas(prompt)

        buckets: dict[str, list[str]] = {name: [] for name, _ in _BUCKETS}
        labels = []
        for p in papers:
            hay = f"{p['title']}".lower() + " " + core_ideas.get(p["paper_id"], "").lower()
            assigned = [name for name, kws in _BUCKETS if any(k in hay for k in kws)]
            if not assigned:
                assigned = [_BUCKETS[0][0]]
            for name in assigned:
                buckets[name].append(p["paper_id"])
            labels.append({
                "paper_id": p["paper_id"],
                "function": assigned,
                "domain": [],
                "model_type": [],
                "supervision": [],
            })

        roots = [
            {"name": name, "description": "", "paper_ids": ids, "children": []}
            for name, ids in buckets.items()
            if ids
        ]
        timeline = [
            {
                "year": p["year"],
                "paper_id": p["paper_id"],
                "title": p["title"],
                "contribution": core_ideas.get(p["paper_id"], "")[:160],
                "relations": [],
            }
            for p in sorted(papers, key=lambda p: p["year"] or 0)
        ]
        return json.dumps(
            {"topic": topic, "roots": roots, "labels": labels, "timeline": timeline},
            ensure_ascii=False,
        )

    @staticmethod
    def _parse_core_ideas(prompt: str) -> dict[str, str]:
        ideas: dict[str, str] = {}
        in_block = False
        for line in prompt.splitlines():
            if line.strip().startswith("CORE IDEAS:"):
                in_block = True
                continue
            if in_block:
                stripped = line.strip()
                if not stripped or stripped.startswith("Output"):
                    break
                m = _CORE_IDEA_LINE.match(stripped)
                if m:
                    ideas[m.group("id").strip()] = m.group("idea").strip()
        return ideas

    # --- write --------------------------------------------------------------

    def _write(self, prompt: str) -> str:
        section_id = parse_marker(prompt, "SECTION_ID")
        title = parse_marker(prompt, "SECTION_TITLE")
        evs = parse_evidence_block(prompt)
        # Rotate the evidence window by section index so different sections get
        # distinct claims offline (the live LLM self-selects by section title).
        digits = re.search(r"\d+", section_id)
        if evs and digits:
            offset = (int(digits.group()) * 3) % len(evs)
            evs = evs[offset:] + evs[:offset]
        claims = [
            {
                "sentence": f"This section reviews {title.lower()}.",
                "claim_type": "transition",
                "citations": [],
                "is_speculation": True,
            }
        ]
        for e in evs[:4]:
            claims.append(
                {
                    "sentence": e["text"],
                    "claim_type": e["claim_type"],
                    "citations": [e["evidence_id"]],
                    "is_speculation": False,
                }
            )
        return json.dumps(
            {"section": {"section_id": section_id, "title": title, "claims": claims}},
            ensure_ascii=False,
        )

    # --- relevance (offline keeps every candidate; fixture is pre-curated) --

    def _relevance(self, prompt: str) -> str:
        papers = parse_paper_lines(prompt)
        return json.dumps({"relevant_ids": [p["paper_id"] for p in papers]}, ensure_ascii=False)

    # --- verify -------------------------------------------------------------

    def _verify(self, prompt: str) -> str:
        sentence = parse_marker(prompt, "SENTENCE")
        cited = parse_evidence_block(prompt)
        status, reason = lexical_status(sentence, [c["text"] for c in cited])
        return json.dumps({"status": status, "reason": reason}, ensure_ascii=False)
