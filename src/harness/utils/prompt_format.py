"""Shared prompt-block format.

Agents render machine-readable, LLM-readable blocks with these helpers; the
offline MockLLM parses the same blocks with the ``parse_*`` helpers. Defining
the format in one place keeps the two sides in lockstep.

Evidence line:   [evidence_id] (claim_type) verbatim text on one line
Paper line:      [paper_id] YEAR | Title
"""
from __future__ import annotations

import re

STAGE_MARKER = "STAGE:"

_EVIDENCE_LINE = re.compile(r"^\[(?P<id>[^\]]+)\]\s*\((?P<type>[^)]*)\)\s*(?P<text>.*)$")
_PAPER_LINE = re.compile(r"^\[(?P<id>[^\]]+)\]\s*(?P<year>\S+)\s*\|\s*(?P<title>.*)$")


def _one_line(text: str) -> str:
    return " ".join((text or "").split())


# --- rendering (used by agents) -------------------------------------------
# The single-line renderers below are the canonical format: both the budget
# trim and the offline MockLLM parser depend on it, so keep them in one place.


def _evidence_line(ev) -> str:
    return f"[{ev.evidence_id}] ({ev.claim_type}) {_one_line(ev.evidence_text)}"


def _paper_line(p) -> str:
    year = p.year if getattr(p, "year", None) else "n.d."
    return f"[{p.paper_id}] {year} | {_one_line(p.title)}"


def render_marker(name: str, value) -> str:
    return f"{name}: {value}"


def render_evidence_block(evidences, header: str | None = None, budget: int | None = None) -> str:
    header = header or "EVIDENCE (cite ONLY these evidence_id values, verbatim):"
    if budget is not None:
        from ..compaction import fit_to_budget
        evidences = fit_to_budget(list(evidences), _evidence_line, budget)
    return "\n".join([header] + [_evidence_line(ev) for ev in evidences])


def render_paper_lines(papers, header: str = "PAPERS:", budget: int | None = None) -> str:
    if budget is not None:
        from ..compaction import fit_to_budget
        papers = fit_to_budget(list(papers), _paper_line, budget)
    return "\n".join([header] + [_paper_line(p) for p in papers])


# --- parsing (used by offline MockLLM) ------------------------------------


def parse_stage(prompt: str) -> str:
    m = re.search(rf"^{re.escape(STAGE_MARKER)}\s*(\w+)", prompt, re.MULTILINE)
    return m.group(1).strip().lower() if m else ""


def parse_marker(prompt: str, name: str) -> str:
    m = re.search(rf"^{re.escape(name)}:\s*(.*)$", prompt, re.MULTILINE)
    return m.group(1).strip() if m else ""


def parse_evidence_block(prompt: str) -> list[dict]:
    out = []
    for line in prompt.splitlines():
        m = _EVIDENCE_LINE.match(line.strip())
        if m:
            out.append(
                {
                    "evidence_id": m.group("id").strip(),
                    "claim_type": m.group("type").strip(),
                    "text": m.group("text").strip(),
                }
            )
    return out


def parse_paper_lines(prompt: str) -> list[dict]:
    out = []
    for line in prompt.splitlines():
        m = _PAPER_LINE.match(line.strip())
        if m:
            year_raw = m.group("year")
            try:
                year = int(year_raw)
            except ValueError:
                year = None
            out.append(
                {
                    "paper_id": m.group("id").strip(),
                    "year": year,
                    "title": m.group("title").strip(),
                }
            )
    return out
