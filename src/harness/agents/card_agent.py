"""Stage 3b: grounded per-paper understanding (PaperCard).

The card is generated from that paper's evidence ONLY. Fields with no
supporting evidence are left empty and named in ``insufficient_evidence`` — the
model is instructed never to invent. The fallback (on LLM failure) is itself
grounded: it fills fields deterministically from evidence by claim_type.
"""
from __future__ import annotations

import logging

from ..schemas import (
    CARD_FIELD_BY_CLAIM_TYPE as _FIELD_BY_TYPE,
    CARD_GROUNDED_FIELDS as _GROUNDED_FIELDS,
    Evidence,
    PaperCard,
    PaperRef,
)
from ..utils.json_utils import call_json
from ..utils.prompt_format import render_evidence_block, render_marker


class CardAgent:
    def __init__(self, llm, logger: logging.Logger | None = None) -> None:
        self.llm = llm
        self.logger = logger or logging.getLogger("survey_harness")

    def build_card(
        self, paper: PaperRef, evidences: list[Evidence], budget: int | None = None
    ) -> PaperCard:
        if not evidences:
            return self._fallback(paper, [], "no evidence available")

        valid_ids = {e.evidence_id for e in evidences}
        try:
            data = call_json(
                self.llm,
                lambda retry: self._prompt(paper, evidences, retry, budget),
                logger=self.logger,
                stage="CardAgent",
                system="Extract a concise evidence-grounded paper card. Return JSON only.",
                temperature=0.0,
                max_tokens=900,
                extra={"thinking_mode": False},
            )
            card_data = data.get("card", data)
            card_data.setdefault("paper_id", paper.paper_id)
            card_data.setdefault("title", paper.title)
            card_data.setdefault("year", paper.year)
            card_data.setdefault("venue", paper.venue)
            # Discard any citation the model hallucinated outside the bank.
            card_data["evidence_ids"] = [
                x for x in card_data.get("evidence_ids", []) if x in valid_ids
            ]
            card = PaperCard.model_validate(card_data)
            # An empty-but-valid card (e.g. {"card": {}}) would otherwise pass
            # with insufficient_evidence=[] — hiding that nothing was grounded.
            if not any(getattr(card, f) for f in _GROUNDED_FIELDS):
                raise ValueError("card has no grounded content fields")
            self.logger.info("CardAgent built card for %s.", paper.paper_id)
            return card
        except Exception as exc:
            self.logger.warning("CardAgent falling back for %s: %s", paper.paper_id, exc)
            return self._fallback(paper, evidences, str(exc))

    def _fallback(self, paper: PaperRef, evidences: list[Evidence], reason: str) -> PaperCard:
        """Deterministic, still-grounded card: fill fields from evidence by type."""
        self.logger.debug("CardAgent fallback for %s (%s).", paper.paper_id, reason)
        fields: dict[str, str] = {}
        for ev in evidences:
            field = _FIELD_BY_TYPE.get(ev.claim_type)
            if field and not fields.get(field):
                fields[field] = ev.evidence_text
        if not fields.get("core_idea"):
            fields["core_idea"] = fields.get("method") or fields.get("task") or ""
        insufficient = [f for f in _GROUNDED_FIELDS if not fields.get(f)]
        return PaperCard(
            paper_id=paper.paper_id,
            title=paper.title,
            year=paper.year,
            venue=paper.venue,
            evidence_ids=[e.evidence_id for e in evidences],
            insufficient_evidence=insufficient,
            **fields,
        )

    @staticmethod
    def _prompt(
        paper: PaperRef, evidences: list[Evidence], retry: bool, budget: int | None = None
    ) -> str:
        retry_note = ""
        if retry:
            retry_note = (
                "\nYour previous reply was not valid JSON. Reply with the JSON object ONLY.\n"
            )
        evidence_block = render_evidence_block(evidences, budget=budget)
        return f"""{render_marker("STAGE", "cards")}
{render_marker("PAPER_ID", paper.paper_id)}
{render_marker("TITLE", paper.title)}
{render_marker("YEAR", paper.year)}

You are summarizing ONE paper into a standardized card. Use ONLY the evidence
below. Do NOT use outside knowledge and do NOT invent facts, numbers, or claims.
For every field you fill, the content must be supported by the evidence, and you
must include the evidence_id(s) you relied on in "evidence_ids". If a field is
not supported by any evidence, set it to "" and add its name to
"insufficient_evidence". Do not report experimental numbers unless they appear
verbatim in the evidence.

{evidence_block}

Output a single JSON object ONLY, no code fences, shaped exactly as:
{{"card": {{
  "paper_id": "{paper.paper_id}",
  "task": "", "core_idea": "", "method": "", "architecture": "",
  "training_objective": "", "data_or_env": "", "evaluation": "",
  "main_results": "", "limitations": "", "relation_prior": "", "relation_future": "",
  "evidence_ids": [], "insufficient_evidence": []
}}}}
{retry_note}"""
