"""Quality signal: enrich papers with real citation counts from Semantic Scholar.

Neither the arXiv API nor Sciverse search results carry citation counts, so we
look them up in one batch call keyed by arXiv-id / DOI. This is the "quality"
input to ranking; it is strictly best-effort — any failure (network, rate
limit, unmatched paper) leaves ``citation_count = None`` and ranking falls back
to venue/peer-review proxies. One HTTP call for the whole pool.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Any

import requests

from .schemas import PaperRef

_RETRYABLE = {429, 500, 502, 503, 504}


def _s2_id(paper: PaperRef) -> str | None:
    if paper.arxiv_id:
        base = re.sub(r"v\d+$", "", paper.arxiv_id.strip())  # S2 wants the versionless id
        return f"ARXIV:{base}" if base else None
    if paper.doi:
        return f"DOI:{paper.doi.strip()}"
    return None


def enrich_citations(
    papers: list[PaperRef],
    *,
    settings: Any,
    session: Any | None = None,
    logger: logging.Logger | None = None,
    max_attempts: int = 3,
    backoff: float = 2.0,
) -> None:
    """Set ``paper.citation_count`` in place for papers resolvable in Semantic
    Scholar. Best-effort and fail-open — never raises. Retries transient
    rate-limit/5xx responses with backoff (unauthenticated S2 429s often clear;
    set SEMANTIC_SCHOLAR_API_KEY for reliable, higher limits)."""
    logger = logger or logging.getLogger("survey_harness")
    if not getattr(settings, "enable_citation_enrichment", True):
        return

    pairs = [(p, sid) for p in papers if (sid := _s2_id(p))]
    if not pairs:
        logger.info("Citation enrichment: no papers had an arXiv id or DOI to look up.")
        return

    base = (getattr(settings, "semantic_scholar_api_base", None)
            or "https://api.semanticscholar.org/graph/v1").rstrip("/")
    headers = {}
    api_key = getattr(settings, "semantic_scholar_api_key", None)
    if api_key:
        headers["x-api-key"] = api_key

    session = session or requests.Session()
    resp = None
    for attempt in range(max(1, max_attempts)):
        try:
            resp = session.post(
                f"{base}/paper/batch",
                params={"fields": "citationCount,year,venue"},
                json={"ids": [sid for _, sid in pairs]},
                headers=headers,
                timeout=30,
            )
        except Exception as exc:  # network / timeout
            logger.warning("Citation enrichment skipped (request failed: %s).", exc)
            return
        if resp.status_code < 400:
            break
        if resp.status_code in _RETRYABLE and attempt < max_attempts - 1:
            wait = backoff * (2 ** attempt)
            logger.info("S2 HTTP %s; retrying in %.0fs.", resp.status_code, wait)
            if wait > 0:
                time.sleep(wait)
            continue
        logger.warning("Citation enrichment skipped (S2 HTTP %s: %s).", resp.status_code, resp.text[:160])
        return

    if resp is None:
        return
    try:
        data = resp.json()
    except ValueError:
        logger.warning("Citation enrichment skipped (S2 returned non-JSON).")
        return
    if not isinstance(data, list) or len(data) != len(pairs):
        logger.warning("Citation enrichment skipped (unexpected S2 response shape).")
        return

    matched = 0
    for (paper, _), entry in zip(pairs, data):
        if isinstance(entry, dict) and entry.get("citationCount") is not None:
            try:
                paper.citation_count = int(entry["citationCount"])
                matched += 1
            except (TypeError, ValueError):
                continue
    logger.info("Citation enrichment: matched %d/%d papers in Semantic Scholar.", matched, len(papers))
