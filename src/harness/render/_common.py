"""Shared render helpers so HTML and Markdown agree on what counts as flagged."""
from __future__ import annotations

# Verdict statuses that a reader should look at (shown in the attention list and
# counted in the headline "flagged" stat — the two must never disagree).
FLAGGED_STATUSES = {"unsupported", "overclaim", "uncited", "partially_supported"}


def paragraphs(claims: list, max_len: int = 4) -> list[list]:
    """Group a section's sentence-level claims into readable sub-paragraphs.

    Starts a new paragraph at a transition/framing sentence (is_speculation) and
    caps paragraph length, so a long section reads as a few paragraphs rather
    than one undivided wall of text.
    """
    groups: list[list] = []
    current: list = []
    for claim in claims:
        if current and (getattr(claim, "is_speculation", False) or len(current) >= max_len):
            groups.append(current)
            current = []
        current.append(claim)
    if current:
        groups.append(current)
    return groups


def flagged_claims(verified) -> list[tuple]:
    """(claim, verdict) pairs whose verdict needs attention, in document order."""
    by_id = {v.claim_id: v for v in verified.verdicts}
    out: list[tuple] = []
    for section in verified.draft.sections:
        for claim in section.claims:
            verdict = by_id.get(claim.claim_id)
            if verdict and verdict.status in FLAGGED_STATUSES:
                out.append((claim, verdict))
    return out
