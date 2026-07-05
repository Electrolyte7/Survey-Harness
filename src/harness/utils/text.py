"""Small text helpers shared by the offline MockLLM and the verifier fallback."""
from __future__ import annotations

import re

_WORD = re.compile(r"[a-z0-9]+")
_STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "as",
    "is", "are", "be", "by", "that", "this", "it", "its", "we", "our", "can",
    "from", "at", "which", "these", "their", "than", "into", "such", "not",
}


def content_words(text: str) -> set[str]:
    return {w for w in _WORD.findall((text or "").lower()) if w not in _STOP and len(w) > 1}


def support_ratio(sentence: str, evidence_text: str) -> float:
    """Fraction of the sentence's content words that appear in the evidence.

    A cheap, dependency-free stand-in for semantic entailment: high when the
    sentence is grounded in the evidence, low when it drifts away from it.
    A sentence with no content words (all stopwords / digits / single chars)
    scores 0.0 — for verification we do not treat a contentless sentence as
    supported.
    """
    s = content_words(sentence)
    if not s:
        return 0.0
    e = content_words(evidence_text)
    return len(s & e) / len(s)


def lexical_status(sentence: str, evidence_texts: list[str]) -> tuple[str, str]:
    """Deterministic support verdict from lexical overlap, shared by the
    verifier's fallback and the offline MockLLM so the two never diverge."""
    best = max((support_ratio(sentence, t) for t in evidence_texts), default=0.0)
    if best >= 0.6:
        status = "supported"
    elif best >= 0.3:
        status = "partially_supported"
    else:
        status = "unsupported"
    return status, f"lexical support_ratio={best:.2f}"
