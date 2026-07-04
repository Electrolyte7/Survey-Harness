"""Discovery relevance filter.

Keyword retrieval (Sciverse BM25) returns papers that merely match a term or an
author name — a survey on "World Models" should not include a paper on laughter
linguistics that matched "generative", nor a biographical note that matched
"Schmidhuber". Grounded != relevant, so after deterministic retrieval we ask the
LLM which candidates genuinely belong in a survey on the topic. On any failure
it keeps all papers (never nukes the survey).
"""
from __future__ import annotations

import logging

from ..schemas import PaperRef
from ..utils.json_utils import call_json
from ..utils.prompt_format import render_marker, render_paper_lines


class RelevanceAgent:
    def __init__(self, llm, logger: logging.Logger | None = None) -> None:
        self.llm = llm
        self.logger = logger or logging.getLogger("survey_harness")

    def filter(self, topic: str, papers: list[PaperRef], max_keep: int) -> list[PaperRef]:
        if len(papers) <= 1:
            return papers[:max_keep]
        try:
            data = call_json(
                self.llm,
                lambda retry: self._prompt(topic, papers, retry),
                logger=self.logger,
                stage="RelevanceAgent",
            )
            relevant = {str(x) for x in data.get("relevant_ids", [])}
            kept = [p for p in papers if p.paper_id in relevant]
            if not kept:
                raise ValueError("relevance filter returned no known ids")
            dropped = [p.title for p in papers if p.paper_id not in relevant]
            self.logger.info(
                "Relevance: kept %d/%d papers; dropped %d off-topic (%s).",
                len(kept), len(papers), len(dropped),
                "; ".join(t[:40] for t in dropped[:5]) or "none",
            )
            return kept[:max_keep]
        except Exception as exc:
            self.logger.warning("RelevanceAgent kept all papers (filter failed: %s).", exc)
            return papers[:max_keep]

    @staticmethod
    def _prompt(topic: str, papers: list[PaperRef], retry: bool) -> str:
        retry_note = "\nReply with the JSON object ONLY.\n" if retry else ""
        return f"""{render_marker("STAGE", "relevance")}
{render_marker("TOPIC", topic)}

Decide which candidate papers genuinely belong in an academic survey on the TOPIC
above. KEEP a paper only if its core subject is the topic. EXCLUDE: off-topic
papers, news or biographical announcements, and papers that merely mention a
topic keyword or an author name in passing.

CANDIDATES:
{render_paper_lines(papers)}

Return the paper_id values to KEEP. Output a single JSON object ONLY, no code
fences:
{{"relevant_ids": ["<paper_id>"]}}
{retry_note}"""
