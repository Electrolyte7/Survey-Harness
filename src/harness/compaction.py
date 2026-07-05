"""Context compaction — keep every LLM prompt under a token budget.

Budget-driven and dormant until needed: below budget the full content passes
(behavior unchanged at today's scale); above budget the callers rank-then-trim
and fall back to map-reduce, so a prompt can never overflow the model window.

Dependency-light: a char-based token proxy plus the local lexical relevance in
``utils.text`` (no tokenizer, no embeddings, no API). Items are duck-typed
(Evidence: ``.evidence_text``/``.claim_type``/``.score``; PaperRef:
``.title``/``.abstract``/``.score``) so this module stays decoupled from schemas.
"""
from __future__ import annotations

from typing import Any, Callable

from .utils.text import support_ratio

_CHARS_PER_TOKEN = 4
# Reserve for a prompt's fixed instruction template + output headroom; the
# dynamic block (evidence/cards/candidates) gets the rest of the budget.
_TEMPLATE_RESERVE_TOKENS = 2000


def estimate_tokens(text: str) -> int:
    """Cheap char-based token estimate. Swap for tiktoken here if ever added."""
    return max(1, len(text or "") // _CHARS_PER_TOKEN)


def block_budget(total_budget_tokens: int) -> int:
    """Tokens available for the dynamic block after reserving template/output."""
    return max(500, int(total_budget_tokens) - _TEMPLATE_RESERVE_TOKENS)


def fit_to_budget(items: list, render_one: Callable[[Any], str], budget: int) -> list:
    """Keep items (in the given order) while their rendered token sum stays within
    budget. Always keeps at least one item so a block is never empty."""
    kept: list = []
    used = 0
    for item in items:
        cost = estimate_tokens(render_one(item))
        if kept and used + cost > budget:
            break
        kept.append(item)
        used += cost
    return kept


def batches_by_budget(items: list, render_one: Callable[[Any], str], budget: int) -> list[list]:
    """Split items into consecutive chunks, each within budget (a single oversized
    item forms its own chunk). Covers every item — used for map-reduce."""
    batches: list[list] = []
    current: list = []
    used = 0
    for item in items:
        cost = estimate_tokens(render_one(item))
        if current and used + cost > budget:
            batches.append(current)
            current = []
            used = 0
        current.append(item)
        used += cost
    if current:
        batches.append(current)
    return batches


def rank_evidence(evidences: list, query: str, top_k: int | None = None) -> list:
    """Evidence sorted by lexical relevance to ``query`` (e.g. a section title),
    tie-broken by the existing quality+recency ``score``. Does NOT mutate items."""
    ranked = sorted(
        evidences,
        key=lambda e: (support_ratio(query, e.evidence_text), getattr(e, "score", 0.0) or 0.0),
        reverse=True,
    )
    return ranked[:top_k] if top_k is not None else ranked


def rank_papers(papers: list, query: str, top_k: int | None = None) -> list:
    """Papers sorted by lexical relevance of title+abstract to ``query``."""
    def _text(p: Any) -> str:
        return f"{getattr(p, 'title', '')} {(getattr(p, 'abstract', '') or '')[:300]}"

    ranked = sorted(
        papers,
        key=lambda p: (support_ratio(query, _text(p)), getattr(p, "score", 0.0) or 0.0),
        reverse=True,
    )
    return ranked[:top_k] if top_k is not None else ranked
