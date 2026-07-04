"""Stage 2: deterministic paper discovery.

Per the design (spec §5.1), discovery is deterministic — retrieval and ranking
decide the candidate set, not the LLM. The LLM only explains/writes later, over
evidence that traces back to these papers.
"""
from __future__ import annotations

import logging
import re
from typing import Any

from .schemas import Discovery, PaperRef


def discover(
    topic: str,
    queries: list[str],
    source: Any,
    max_papers: int,
    logger: logging.Logger | None = None,
) -> Discovery:
    logger = logger or logging.getLogger("survey_harness")
    if not queries:
        queries = [topic]

    refs = source.search_papers(queries, max_papers)
    refs = _dedupe_titles(refs, logger)
    refs = _dedupe_ids(refs)
    # Rank by breadth of query match, then recency.
    refs.sort(key=lambda p: (len(p.matched_queries), p.year or 0), reverse=True)

    if len(refs) > max_papers:
        logger.info("Discovery found %d papers; capping at %d.", len(refs), max_papers)
        refs = refs[:max_papers]

    logger.info("Discovery: %d papers for topic %r via %d queries.", len(refs), topic, len(queries))
    return Discovery(topic=topic, papers=refs)


def _norm_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()


def _dedupe_titles(refs: list[PaperRef], logger: logging.Logger) -> list[PaperRef]:
    """Drop papers with a duplicate normalized title.

    The source dedupes by doc_id/unique_id, but the same paper often appears
    twice with distinct ids (e.g. two indexed copies / v1 & v2), which the id
    keys miss. Keep the first occurrence of each normalized title.
    """
    seen: set[str] = set()
    out: list[PaperRef] = []
    dropped = 0
    for ref in refs:
        key = _norm_title(ref.title)
        if key and key in seen:
            dropped += 1
            continue
        if key:
            seen.add(key)
        out.append(ref)
    if dropped:
        logger.info("Dropped %d duplicate-title papers.", dropped)
    return out


def _dedupe_ids(refs: list[PaperRef]) -> list[PaperRef]:
    """Suffix any colliding paper_ids so every reference has a GLOBALLY unique id.

    True duplicates are already merged by the source (by doc_id/unique_id);
    a remaining collision is two distinct papers that happened to slug the same.
    The candidate suffix is checked against all ids already assigned, so a
    generated ``base-2`` can never clash with a pre-existing ``base-2``.
    """
    seen: set[str] = set()
    for ref in refs:
        base = ref.paper_id
        candidate = base
        suffix = 1
        while candidate in seen:
            suffix += 1
            candidate = f"{base}-{suffix}"
        ref.paper_id = candidate
        seen.add(candidate)
    return refs
