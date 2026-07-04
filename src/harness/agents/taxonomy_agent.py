"""Stage 4: taxonomy + timeline, grounded on the (already grounded) paper cards."""
from __future__ import annotations

import logging

from ..schemas import Cards, TaxonomyNode, TaxonomyResult, TimelineEntry
from ..utils.json_utils import call_json
from ..utils.prompt_format import render_marker, render_paper_lines


class TaxonomyAgent:
    def __init__(self, llm, logger: logging.Logger | None = None) -> None:
        self.llm = llm
        self.logger = logger or logging.getLogger("survey_harness")

    def build(self, cards: Cards) -> TaxonomyResult:
        if not cards.cards:
            return TaxonomyResult(topic=cards.topic)
        try:
            data = call_json(
                self.llm,
                lambda retry: self._prompt(cards, retry),
                logger=self.logger,
                stage="TaxonomyAgent",
            )
            data.setdefault("topic", cards.topic)
            result = TaxonomyResult.model_validate(data)
            if not result.roots and not result.timeline:
                raise ValueError("empty taxonomy")
            self.logger.info(
                "TaxonomyAgent built %d roots, %d timeline entries.",
                len(result.roots), len(result.timeline),
            )
            return result
        except Exception as exc:
            self.logger.warning("TaxonomyAgent falling back: %s", exc)
            return self._fallback(cards)

    def _fallback(self, cards: Cards) -> TaxonomyResult:
        """Flat single-root taxonomy + a timeline sorted by year from the cards."""
        paper_ids = [c.paper_id for c in cards.cards]
        root = TaxonomyNode(
            name=cards.topic,
            description="All surveyed papers (taxonomy fallback).",
            paper_ids=paper_ids,
        )
        timeline = [
            TimelineEntry(
                year=c.year,
                paper_id=c.paper_id,
                title=c.title,
                contribution=c.core_idea or c.method or "",
            )
            for c in sorted(cards.cards, key=lambda c: c.year or 0)
        ]
        return TaxonomyResult(topic=cards.topic, roots=[root], timeline=timeline)

    @staticmethod
    def _prompt(cards: Cards, retry: bool) -> str:
        retry_note = "\nReply with the JSON object ONLY.\n" if retry else ""
        core_ideas = "\n".join(
            f"[{c.paper_id}] {(c.core_idea or c.method or '')[:160]}" for c in cards.cards
        )
        return f"""{render_marker("STAGE", "taxonomy")}
{render_marker("TOPIC", cards.topic)}

You are organizing the surveyed papers into a taxonomy and a timeline. Use ONLY
the papers listed. Assign each paper to categories; a paper may belong to
several. Do not invent papers.

{render_paper_lines(cards.cards)}

CORE IDEAS:
{core_ideas}

Output a single JSON object ONLY, no code fences, shaped exactly as:
{{"topic": "{cards.topic}",
  "roots": [{{"name": "", "description": "", "paper_ids": [], "children": []}}],
  "labels": [{{"paper_id": "", "function": [], "domain": [], "model_type": [], "supervision": []}}],
  "timeline": [{{"year": 2020, "paper_id": "", "title": "", "contribution": "", "relations": []}}]
}}
{retry_note}"""
