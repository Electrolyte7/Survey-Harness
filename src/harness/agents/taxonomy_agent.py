"""Stage 4: taxonomy + timeline, grounded on the (already grounded) paper cards.

Sends all cards in one call at normal scale. When the card block exceeds the
token budget (many papers), it map-reduces: taxonomy per batch, then a merge
call reconciles the small partial taxonomies — so no single prompt overflows.
"""
from __future__ import annotations

import json
import logging

from ..compaction import batches_by_budget
from ..schemas import Cards, PaperCard, TaxonomyNode, TaxonomyResult, TimelineEntry
from ..utils.json_utils import call_json
from ..utils.prompt_format import render_marker, render_paper_lines


class TaxonomyAgent:
    def __init__(self, llm, logger: logging.Logger | None = None) -> None:
        self.llm = llm
        self.logger = logger or logging.getLogger("survey_harness")

    def build(self, cards: Cards, budget: int | None = None) -> TaxonomyResult:
        if not cards.cards:
            return TaxonomyResult(topic=cards.topic)

        batches = (
            batches_by_budget(cards.cards, self._card_budget_line, budget)
            if budget is not None
            else [cards.cards]
        )
        if len(batches) <= 1:
            return self._single(cards.cards, cards.topic)

        self.logger.info(
            "Taxonomy: %d cards exceed budget -> %d batches + merge.", len(cards.cards), len(batches)
        )
        partials = [self._single(batch, cards.topic) for batch in batches]
        return self._merge(partials, cards.topic)

    # --- single-batch taxonomy (the original path) --------------------------

    def _single(self, card_list: list[PaperCard], topic: str) -> TaxonomyResult:
        try:
            data = call_json(
                self.llm,
                lambda retry: self._prompt(card_list, topic, retry),
                logger=self.logger,
                stage="TaxonomyAgent",
                system="Organize evidence-grounded paper cards into compact taxonomy JSON.",
                temperature=0.0,
                max_tokens=1600,
                extra={"thinking_mode": False},
            )
            data.setdefault("topic", topic)
            result = TaxonomyResult.model_validate(data)
            if not result.roots and not result.timeline:
                raise ValueError("empty taxonomy")
            self.logger.info(
                "TaxonomyAgent built %d roots, %d timeline entries (%d cards).",
                len(result.roots), len(result.timeline), len(card_list),
            )
            return result
        except Exception as exc:
            self.logger.warning("TaxonomyAgent falling back: %s", exc)
            return self._fallback(card_list, topic)

    def _fallback(self, card_list: list[PaperCard], topic: str) -> TaxonomyResult:
        """Flat single-root taxonomy + a timeline sorted by year from the cards."""
        root = TaxonomyNode(
            name=topic,
            description="All surveyed papers (taxonomy fallback).",
            paper_ids=[c.paper_id for c in card_list],
        )
        timeline = [
            TimelineEntry(year=c.year, paper_id=c.paper_id, title=c.title,
                          contribution=c.core_idea or c.method or "")
            for c in sorted(card_list, key=lambda c: c.year or 0)
        ]
        return TaxonomyResult(topic=topic, roots=[root], timeline=timeline)

    # --- map-reduce merge ---------------------------------------------------

    def _merge(self, partials: list[TaxonomyResult], topic: str) -> TaxonomyResult:
        try:
            data = call_json(
                self.llm,
                lambda retry: self._merge_prompt(partials, topic, retry),
                logger=self.logger,
                stage="TaxonomyMerge",
                system="Merge taxonomy JSON fragments. Return JSON only.",
                temperature=0.0,
                max_tokens=1600,
                extra={"thinking_mode": False},
            )
            data.setdefault("topic", topic)
            result = TaxonomyResult.model_validate(data)
            if not result.roots:
                raise ValueError("empty merged taxonomy")
            return result
        except Exception as exc:
            self.logger.warning("Taxonomy merge falling back to deterministic union: %s", exc)
            return self._merge_fallback(partials, topic)

    @staticmethod
    def _merge_fallback(partials: list[TaxonomyResult], topic: str) -> TaxonomyResult:
        roots: dict[str, TaxonomyNode] = {}
        timeline: list[TimelineEntry] = []
        labels = []
        for pt in partials:
            for r in pt.roots:
                if r.name in roots:
                    seen = roots[r.name]
                    seen.paper_ids = list(dict.fromkeys(seen.paper_ids + r.paper_ids))
                else:
                    roots[r.name] = TaxonomyNode(name=r.name, description=r.description, paper_ids=list(r.paper_ids))
            timeline.extend(pt.timeline)
            labels.extend(pt.labels)
        timeline.sort(key=lambda t: t.year or 0)
        return TaxonomyResult(topic=topic, roots=list(roots.values()), labels=labels, timeline=timeline)

    # --- prompts ------------------------------------------------------------

    @staticmethod
    def _card_budget_line(c: PaperCard) -> str:
        return f"[{c.paper_id}] {c.year} | {c.title} :: {(c.core_idea or c.method or '')[:160]}"

    @staticmethod
    def _prompt(card_list: list[PaperCard], topic: str, retry: bool) -> str:
        retry_note = "\nReply with the JSON object ONLY.\n" if retry else ""
        core_ideas = "\n".join(
            f"[{c.paper_id}] {(c.core_idea or c.method or '')[:160]}" for c in card_list
        )
        return f"""{render_marker("STAGE", "taxonomy")}
{render_marker("TOPIC", topic)}

You are organizing the surveyed papers into a taxonomy and a timeline. Use ONLY
the papers listed. Assign each paper to categories; a paper may belong to
several. Do not invent papers.

{render_paper_lines(card_list)}

CORE IDEAS:
{core_ideas}

Output a single JSON object ONLY, no code fences, shaped exactly as:
{{"topic": "{topic}",
  "roots": [{{"name": "", "description": "", "paper_ids": [], "children": []}}],
  "labels": [{{"paper_id": "", "function": [], "domain": [], "model_type": [], "supervision": []}}],
  "timeline": [{{"year": 2020, "paper_id": "", "title": "", "contribution": "", "relations": []}}]
}}
{retry_note}"""

    @staticmethod
    def _merge_prompt(partials: list[TaxonomyResult], topic: str, retry: bool) -> str:
        retry_note = "\nReply with the JSON object ONLY.\n" if retry else ""
        blob = json.dumps(
            [{"roots": [r.model_dump() for r in p.roots],
              "timeline": [t.model_dump() for t in p.timeline]} for p in partials],
            ensure_ascii=False,
        )
        return f"""{render_marker("STAGE", "taxonomy_merge")}
{render_marker("TOPIC", topic)}

Merge these partial taxonomies (each covers a subset of the papers) into ONE
unified taxonomy. Combine overlapping/duplicate categories, keep ALL paper_ids,
and produce a single timeline sorted by year. Do not invent papers.

PARTIALS:
{blob}

Output a single JSON object ONLY, no code fences, shaped exactly as:
{{"topic": "{topic}",
  "roots": [{{"name": "", "description": "", "paper_ids": [], "children": []}}],
  "labels": [],
  "timeline": [{{"year": 2020, "paper_id": "", "title": "", "contribution": "", "relations": []}}]
}}
{retry_note}"""
