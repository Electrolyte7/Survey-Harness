"""Stage 5: the evidence-grounded writer.

Writes one section at a time as sentence-level claims. The rule (spec §6.1) is
"no citation, no factual claim": every factual sentence must carry evidence_ids
from the bank; only transitions / framing / explicit speculation may be
uncited (is_speculation=true). We never silently repair an uncited factual
claim — that is precisely what the verifier is meant to catch downstream.
"""
from __future__ import annotations

import logging

from ..schemas import Claim, Evidence, SurveySection
from ..utils.json_utils import call_json
from ..utils.prompt_format import render_evidence_block, render_marker

MAX_FALLBACK_CLAIMS = 4
# Hard cap on claims kept per section. Without it a verbose LLM writes one
# sentence per evidence row (observed: 40-60+ per section), producing an
# unreadable section and an oversized JSON response prone to parse failures.
MAX_CLAIMS_PER_SECTION = 12
_LANG_NAME = {"en": "English", "zh": "Chinese", "zh-cn": "Chinese", "ja": "Japanese"}


class WriterAgent:
    def __init__(self, llm, logger: logging.Logger | None = None, lang: str = "en") -> None:
        self.llm = llm
        self.logger = logger or logging.getLogger("survey_harness")
        self.lang = lang

    def write_section(
        self,
        section_id: str,
        title: str,
        evidences: list[Evidence],
        budget: int | None = None,
        prior_summary: str = "",
    ) -> SurveySection:
        if not evidences:
            return SurveySection(section_id=section_id, title=title, claims=[])

        valid_ids = {e.evidence_id for e in evidences}
        try:
            data = call_json(
                self.llm,
                lambda retry: self._prompt(section_id, title, evidences, retry, self.lang, budget, prior_summary),
                logger=self.logger,
                stage="WriterAgent",
                max_retries=2,  # LLM occasionally emits malformed JSON; retry buys variance
                system="Write concise evidence-grounded survey claims. Return JSON only.",
                temperature=0.1,
                max_tokens=1200,
                extra={"thinking_mode": False},
            )
            section_data = data.get("section", data)
            raw_claims = section_data.get("claims", [])
            claims: list[Claim] = []
            for i, rc in enumerate(raw_claims):
                citations = [c for c in rc.get("citations", []) if c in valid_ids]
                claims.append(
                    Claim(
                        claim_id=f"{section_id}-c{i}",
                        section_id=section_id,
                        sentence=rc.get("sentence", "").strip(),
                        claim_type=rc.get("claim_type", "statement"),
                        citations=citations,
                        is_speculation=bool(rc.get("is_speculation", False)),
                    )
                )
            claims = [c for c in claims if c.sentence]
            if not claims:
                raise ValueError("no claims produced")
            if len(claims) > MAX_CLAIMS_PER_SECTION:
                self.logger.info(
                    "Section %s produced %d claims; keeping the first %d.",
                    section_id, len(claims), MAX_CLAIMS_PER_SECTION,
                )
                claims = claims[:MAX_CLAIMS_PER_SECTION]
            self.logger.info("WriterAgent wrote %d claims for section %s.", len(claims), section_id)
            return SurveySection(section_id=section_id, title=title, claims=claims)
        except Exception as exc:
            self.logger.warning("WriterAgent falling back for section %s: %s", section_id, exc)
            return self._fallback(section_id, title, evidences)

    def _fallback(self, section_id: str, title: str, evidences: list[Evidence]) -> SurveySection:
        """Deterministic, grounded: one claim per evidence snippet, each cited."""
        claims = [
            Claim(
                claim_id=f"{section_id}-c{i}",
                section_id=section_id,
                sentence=ev.evidence_text,
                claim_type=ev.claim_type,
                citations=[ev.evidence_id],
            )
            for i, ev in enumerate(evidences[:MAX_FALLBACK_CLAIMS])
        ]
        return SurveySection(section_id=section_id, title=title, claims=claims)

    @staticmethod
    def _prompt(
        section_id: str, title: str, evidences: list[Evidence], retry: bool,
        lang: str = "en", budget: int | None = None, prior_summary: str = "",
    ) -> str:
        retry_note = "\nReply with the JSON object ONLY.\n" if retry else ""
        lang_note = ""
        if lang and lang.lower() != "en":
            lang_note = f"\nWrite every sentence value in {_LANG_NAME.get(lang.lower(), lang)}.\n"
        context_note = ""
        if prior_summary:
            context_note = (
                "\nCONTEXT SO FAR (earlier sections — build on this, do NOT repeat it):\n"
                f"{prior_summary}\n"
            )
        return f"""{render_marker("STAGE", "write")}
{render_marker("SECTION_ID", section_id)}
{render_marker("SECTION_TITLE", title)}
{context_note}
Write this section of an academic survey as flowing, coherent prose, expressed
as an ORDERED list of sentence-level claims that read as one connected paragraph.
Rules:
- Write like a real survey: use topic sentences, transitions ("Building on
  this,", "In contrast,", "However,"), and comparisons ACROSS papers so the
  sentences connect into a smooth narrative — not a list of disconnected facts.
- Every sentence that states a fact, method, or result MUST cite one or more
  evidence_id values in "citations", using ONLY the evidence below.
- You MAY add short connective/transition or framing sentences that carry no
  citation to link ideas; mark each of those "is_speculation": true. Keep them
  minimal — the substance must be cited.
- Synthesize; do NOT write one sentence per evidence item. Aim for ~5-10
  sentences, at most 12. Prioritize the most important, well-supported points.
- Do NOT invent facts, numbers, papers, or results. If the evidence does not
  support a statement, do not write it.
- Do not report a number or a superlative ("first", "state-of-the-art") unless it
  appears verbatim in the cited evidence.
- IMPORTANT for valid JSON: do NOT use the double-quote character (") inside any
  sentence value — use single quotes if you must quote a term. Keep each sentence
  on one line with no literal line breaks.

{render_evidence_block(evidences, budget=budget)}

Output a single JSON object ONLY, no code fences, with this EXACT shape. Close it
with exactly one ] then one closing brace — do NOT add extra brackets at the end:
{{"claims": [
  {{"sentence": "", "claim_type": "", "citations": ["evidence_id"], "is_speculation": false}}
]}}
{lang_note}{retry_note}"""
