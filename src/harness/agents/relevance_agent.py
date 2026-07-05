"""Discovery relevance filter.

Keyword retrieval (Sciverse BM25) returns papers that merely match a term or an
author name — a survey on "World Models" should not include a paper on laughter
linguistics that matched "generative", nor a biographical note that matched
"Schmidhuber". Grounded != relevant, so after deterministic retrieval we ask the
LLM which candidates genuinely belong in a survey on the topic. On any failure
it keeps all papers (never nukes the survey).

At scale the candidate pool can exceed the prompt budget. When it does, we
rerank by lexical relevance to the topic (so the most-likely-relevant survive),
split into budgeted batches, and UNION the kept ids across batches. Below budget
this is a single call in the original order — identical to before.
"""
from __future__ import annotations

import logging

from ..compaction import batches_by_budget, rank_papers
from ..schemas import PaperRef
from ..utils.json_utils import call_json, extract_json
from ..utils.prompt_format import _paper_line, render_marker, render_paper_lines


class RelevanceAgent:
    def __init__(self, llm, logger: logging.Logger | None = None) -> None:
        self.llm = llm
        self.logger = logger or logging.getLogger("survey_harness")

    def filter(
        self,
        topic: str,
        papers: list[PaperRef],
        max_keep: int,
        budget: int | None = None,
    ) -> list[PaperRef]:
        if len(papers) <= 1:
            return papers[:max_keep]

        ordered = list(papers)
        batches = (
            batches_by_budget(ordered, _paper_line, budget) if budget is not None else [ordered]
        )
        if len(batches) > 1:
            # Over budget: rerank so the most-relevant candidates survive the
            # split, then re-batch and union the per-batch keeps.
            ordered = rank_papers(papers, topic)
            batches = batches_by_budget(ordered, _paper_line, budget)
            self.logger.info(
                "Relevance: %d candidates exceed budget -> %d batches (union).",
                len(papers), len(batches),
            )

        keep_ids: set[str] = set()
        for batch in batches:
            keep_ids |= {p.paper_id for p in self._filter_batch(topic, batch)}

        kept = [p for p in ordered if p.paper_id in keep_ids]
        if not kept:
            # Never nuke the whole survey: if the filter dropped every paper,
            # assume it misfired and keep all. (A single legitimately off-topic
            # batch is fine to drop — this guard is for the all-or-nothing case.)
            self.logger.warning("Relevance dropped all %d papers; keeping all (fail-open).", len(papers))
            return papers[:max_keep]
        dropped = [p.title for p in ordered if p.paper_id not in keep_ids]
        self.logger.info(
            "Relevance: kept %d/%d papers; dropped %d off-topic (%s).",
            len(kept), len(papers), len(dropped),
            "; ".join(t[:40] for t in dropped[:5]) or "none",
        )
        return kept[:max_keep]

    def _filter_batch(self, topic: str, batch: list[PaperRef]) -> list[PaperRef]:
        """LLM relevance over one batch. On an LLM/JSON *error* we fail open (keep
        the whole batch); a valid 'keep none' reply is trusted — the batch may be
        genuinely off-topic. The all-dropped safety net lives in filter()."""
        if not batch:
            return []
        try:
            data = self._call_bounded_json(topic, batch)
            relevant = {str(x) for x in data.get("relevant_ids", [])}
            return [p for p in batch if p.paper_id in relevant]
        except Exception as exc:
            self.logger.warning("RelevanceAgent kept batch of %d (filter failed: %s).", len(batch), exc)
            return list(batch)

    def _call_bounded_json(self, topic: str, batch: list[PaperRef]) -> dict:
        prompt = self._prompt(topic, batch, retry=False)
        if hasattr(self.llm, "complete"):
            response = self.llm.complete(
                messages=[
                    {
                        "role": "system",
                        "content": "You are a fast paper relevance classifier. Return JSON only.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=600,
                extra={"thinking_mode": False},
            )
            return extract_json(response.content)
        return call_json(
            self.llm,
            lambda retry: self._prompt(topic, batch, retry),
            logger=self.logger,
            stage="RelevanceAgent",
        )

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
