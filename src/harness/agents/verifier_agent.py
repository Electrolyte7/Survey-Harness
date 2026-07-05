"""Stage 6: the citation verifier — the anti-hallucination core.

For every claim it runs, in order:
  1. Deterministic referential integrity — a factual sentence must cite, and
     every cited id must exist in the evidence bank (spec §6.3).
  2. Deterministic numeric guard — any number/superlative in the sentence must
     trace to the cited evidence, else it is an overclaim (spec §6.4).
  3. An LLM content check (supported / partially / unsupported / overclaim),
     with a dependency-free lexical fallback when the LLM is unavailable.

Steps 1–2 hold even with no LLM, so verification never silently passes.
"""
from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor

from ..schemas import Claim, Evidence, SurveyDraft, VerifiedSurvey, Verdict
from ..utils.json_utils import call_json
from ..utils.prompt_format import render_marker
from ..utils.text import lexical_status

_SUPERLATIVES = re.compile(
    r"\b(first|largest|biggest|best|only|most|state[- ]of[- ]the[- ]art|sota|"
    r"outperform\w*|unprecedented|novel|fastest|highest)\b",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"\d[\d,.]*\s?[kKmMbB%]?")
_ALLOWED = {
    "supported", "partially_supported", "unsupported", "overclaim",
    "uncited", "not_applicable",
}


def _is_strict(sentence: str) -> bool:
    return bool(_NUMBER.search(sentence) or _SUPERLATIVES.search(sentence))


def _norm_number(token: str) -> str:
    return token.strip().strip(".,").replace(" ", "").lower()


def _numbers_supported(sentence: str, cited: list[Evidence]) -> bool:
    """True unless the sentence states a number absent from the cited evidence.

    Uses exact normalized-token matching, not substring: '5' does NOT match
    inside '50', and '2018.' matches '2018,'. This is a coarse backstop — it
    catches figures that appear nowhere in the evidence; context (e.g. "8 GPUs"
    vs "Table 8") is left to the LLM.
    """
    sent_numbers = {_norm_number(n) for n in _NUMBER.findall(sentence)}
    sent_numbers = {n for n in sent_numbers if any(ch.isdigit() for ch in n)}
    if not sent_numbers:
        return True
    ev_text = " ".join(e.evidence_text for e in cited)
    ev_numbers = {_norm_number(n) for n in _NUMBER.findall(ev_text)}
    return sent_numbers <= ev_numbers


def _unsupported_superlatives(sentence: str, cited: list[Evidence]) -> list[str]:
    """Superlative words in the sentence that do not appear in the evidence."""
    ev_norm = re.sub(r"[^a-z0-9]", "", " ".join(e.evidence_text for e in cited).lower())
    missing = []
    for match in _SUPERLATIVES.findall(sentence):
        word = re.sub(r"[^a-z0-9]", "", match.lower())
        if word and word not in ev_norm:
            missing.append(match)
    return missing


def _normalize_status(value) -> str:
    s = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if s in _ALLOWED:
        return s
    # Order matters: negative/qualified verdicts must be matched before the bare
    # "support" substring, else "not_supported" / "unsupported." → "supported".
    if "unsupport" in s or "not_support" in s or "no_support" in s:
        return "unsupported"
    if "uncited" in s or "no_citation" in s:
        return "uncited"
    if "partial" in s:
        return "partially_supported"
    if "over" in s:
        return "overclaim"
    if "support" in s:
        return "supported"
    return "unsupported"


class VerifierAgent:
    def __init__(
        self, llm, logger: logging.Logger | None = None, max_workers: int = 1
    ) -> None:
        self.llm = llm
        self.logger = logger or logging.getLogger("survey_harness")
        self.max_workers = max(1, max_workers)

    def verify(self, draft: SurveyDraft, evidences: list[Evidence]) -> VerifiedSurvey:
        by_id = {e.evidence_id: e for e in evidences}
        claims = [claim for section in draft.sections for claim in section.claims]
        if self.max_workers > 1 and len(claims) > 1:
            # ThreadPoolExecutor.map preserves input order in its results, so
            # verdicts line up with claims regardless of completion order.
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                verdicts = list(pool.map(lambda c: self._verify_claim(c, by_id), claims))
        else:
            verdicts = [self._verify_claim(c, by_id) for c in claims]
        summary: dict[str, int] = {}
        for v in verdicts:
            summary[v.status] = summary.get(v.status, 0) + 1
        self.logger.info("VerifierAgent verdicts: %s", summary)
        return VerifiedSurvey(draft=draft, verdicts=verdicts, summary=summary)

    def _verify_claim(self, claim: Claim, by_id: dict[str, Evidence]) -> Verdict:
        # 1. Referential integrity (deterministic).
        if not claim.citations:
            # A sentence marked speculative but stating a figure/superlative is a
            # factual claim in disguise — do not let is_speculation exempt it.
            if claim.is_speculation and not _is_strict(claim.sentence):
                return Verdict(
                    claim_id=claim.claim_id,
                    status="not_applicable",
                    reason="Transition / framing sentence; no citation required.",
                )
            if claim.is_speculation:
                return Verdict(
                    claim_id=claim.claim_id,
                    status="uncited",
                    reason="Marked speculative but states a figure or superlative; treated as an uncited factual claim.",
                )
            return Verdict(
                claim_id=claim.claim_id,
                status="uncited",
                reason="Factual claim carries no citation.",
            )
        missing = [c for c in claim.citations if c not in by_id]
        if missing:
            return Verdict(
                claim_id=claim.claim_id,
                status="unsupported",
                reason=f"Cited evidence not found in bank: {missing}",
                checked_citations=claim.citations,
            )

        strict = _is_strict(claim.sentence)
        cited = [by_id[c] for c in claim.citations]

        # 2. LLM (or lexical) content verdict.
        status, reason = self._content_verdict(claim, cited, strict)

        # 3. Deterministic guards (apply regardless of the LLM verdict).
        if status in {"supported", "partially_supported"}:
            if not _numbers_supported(claim.sentence, cited):
                status = "overclaim"
                reason = (reason + " " if reason else "") + (
                    "A specific figure in the sentence does not appear in the cited evidence."
                )
            else:
                missing = _unsupported_superlatives(claim.sentence, cited)
                if missing:
                    status = "overclaim"
                    reason = (reason + " " if reason else "") + (
                        f"Superlative(s) not supported by evidence: {', '.join(missing)}."
                    )

        return Verdict(
            claim_id=claim.claim_id,
            status=status,
            reason=reason,
            checked_citations=claim.citations,
            strict=strict,
        )

    def _content_verdict(self, claim: Claim, cited: list[Evidence], strict: bool) -> tuple[str, str]:
        try:
            data = call_json(
                self.llm,
                lambda retry: self._prompt(claim, cited, strict, retry),
                logger=self.logger,
                stage="VerifierAgent",
                system="Judge cited-evidence support for one claim. Return JSON only.",
                temperature=0.0,
                max_tokens=300,
                extra={"thinking_mode": False},
            )
            return _normalize_status(data.get("status")), str(data.get("reason", "")).strip()
        except Exception as exc:
            self.logger.warning("VerifierAgent lexical fallback for %s: %s", claim.claim_id, exc)
            status, reason = lexical_status(claim.sentence, [e.evidence_text for e in cited])
            return status, "[fallback] " + reason

    @staticmethod
    def _prompt(claim: Claim, cited: list[Evidence], strict: bool, retry: bool) -> str:
        retry_note = "\nReply with the JSON object ONLY.\n" if retry else ""
        strict_note = ""
        if strict:
            strict_note = (
                "\nThis sentence contains a specific number or a superlative claim "
                "(e.g. 'first', 'state-of-the-art'). Mark it 'supported' ONLY if that "
                "exact figure/claim is explicitly present in the evidence; otherwise "
                "'overclaim'.\n"
            )
        evidence_block = "\n".join(
            f"[{e.evidence_id}] ({e.claim_type}) {' '.join(e.evidence_text.split())}" for e in cited
        )
        return f"""{render_marker("STAGE", "verify")}
{render_marker("CLAIM_ID", claim.claim_id)}
{render_marker("SENTENCE", claim.sentence)}

Decide whether the cited evidence supports the sentence. Judge ONLY against the
evidence below — not outside knowledge.

CITED_EVIDENCE:
{evidence_block}
{strict_note}
Return one of: supported | partially_supported | unsupported | overclaim.
- supported: the evidence fully supports the sentence.
- partially_supported: part of the sentence is supported, part is not.
- unsupported: the evidence does not support the sentence.
- overclaim: the sentence asserts more (stronger/broader) than the evidence states.

Output a single JSON object ONLY, no code fences:
{{"status": "", "reason": ""}}
{retry_note}"""
