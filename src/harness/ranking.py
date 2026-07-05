"""Quality + recency ranking (兼具质量与时效性).

Each paper gets a recency score (time-decayed) and a quality score (citation
velocity when a count is known, else venue/peer-review/centrality proxies).
Selection is TWO-TRACK: reserve slots for the top papers by quality AND by
recency (interleaved so the top of the list — which also gets full evidence —
mixes landmark and cutting-edge work), then fill the remainder by a blended
score. This guarantees neither dimension is washed out by the other.
"""
from __future__ import annotations

import logging
import math
from datetime import datetime
from typing import Any

from .schemas import PaperRef

# Citation velocity (cites/year) that maps to a ~1.0 quality contribution.
_VELOCITY_NORM = 30.0

# Substrings marking a prestigious venue (lowercased match against venue text).
_TOP_VENUES = (
    "neurips", "nips", "icml", "iclr", "cvpr", "iccv", "eccv", "acl", "emnlp",
    "naacl", "aaai", "ijcai", "kdd", "sigir", "siggraph", "nature", "science",
    "pnas", "jmlr", "tpami", "ijcv", "tacl", "corl", "rss", "icra", "iros",
)
_PREPRINT_VENUES = {"", "arxiv", "arxiv preprint", "preprint", "arxiv.org"}


def _age_years(paper: PaperRef, now_year: int) -> float:
    if not paper.year:
        return 8.0  # unknown year -> treat as moderately old (low recency)
    return max(0.0, float(now_year - paper.year))


def _recency_score(paper: PaperRef, now_year: int, halflife: float) -> float:
    halflife = halflife if halflife > 0 else 3.0
    return 0.5 ** (_age_years(paper, now_year) / halflife)


def _quality_proxy(paper: PaperRef) -> float:
    venue = (paper.venue or "").strip().lower()
    peer_reviewed = 1.0 if (venue not in _PREPRINT_VENUES) or bool(paper.doi) else 0.0
    top_venue = 1.0 if any(v in venue for v in _TOP_VENUES) else 0.0
    centrality = min(1.0, len(paper.matched_queries) / 3.0)
    return 0.5 * peer_reviewed + 0.3 * top_venue + 0.2 * centrality


def _quality_score(paper: PaperRef, now_year: int) -> float:
    proxy = _quality_proxy(paper)
    if paper.citation_count is None:
        return proxy
    age = max(1.0, float(now_year - (paper.year or now_year)))
    velocity = paper.citation_count / age
    q_cite = min(1.0, math.log1p(velocity) / math.log1p(_VELOCITY_NORM))
    return 0.7 * q_cite + 0.3 * proxy


def rank_papers(
    papers: list[PaperRef],
    *,
    settings: Any,
    top_n: int,
    now_year: int | None = None,
    logger: logging.Logger | None = None,
) -> list[PaperRef]:
    """Score every paper (stored on the PaperRef for transparency) and return the
    two-track selection, ordered, capped to ``top_n``."""
    logger = logger or logging.getLogger("survey_harness")
    if not papers:
        return []
    now_year = now_year or datetime.now().year
    w_q = float(getattr(settings, "rank_quality_weight", 0.5))
    w_r = float(getattr(settings, "rank_recency_weight", 0.5))
    halflife = float(getattr(settings, "rank_recency_halflife_years", 3.0))
    total_w = (w_q + w_r) or 1.0

    for p in papers:
        p.recency_score = _recency_score(p, now_year, halflife)
        p.quality_score = _quality_score(p, now_year)
        p.score = (w_q * p.quality_score + w_r * p.recency_score) / total_w

    if len(papers) <= top_n:
        return sorted(papers, key=lambda p: p.score, reverse=True)

    q_frac = float(getattr(settings, "rank_quality_track_frac", 0.35))
    r_frac = float(getattr(settings, "rank_recency_track_frac", 0.35))
    q_quota = max(1, math.ceil(top_n * q_frac))
    r_quota = max(1, math.ceil(top_n * r_frac))

    quality_it = iter(sorted(papers, key=lambda p: p.quality_score or 0.0, reverse=True))
    recency_it = iter(sorted(papers, key=lambda p: p.recency_score or 0.0, reverse=True))
    blend_sorted = sorted(papers, key=lambda p: p.score or 0.0, reverse=True)

    picked: set[int] = set()
    result: list[PaperRef] = []

    def _take_next(iterator) -> bool:
        for paper in iterator:  # resumes where it left off
            if id(paper) not in picked:
                picked.add(id(paper))
                result.append(paper)
                return True
        return False

    # Interleave the quality and recency tracks up to their quotas.
    q_taken = r_taken = 0
    while (q_taken < q_quota or r_taken < r_quota) and len(result) < top_n:
        progressed = False
        if q_taken < q_quota and _take_next(quality_it):
            q_taken += 1
            progressed = True
        if r_taken < r_quota and len(result) < top_n and _take_next(recency_it):
            r_taken += 1
            progressed = True
        if not progressed:
            break

    # Fill the remainder by blended score.
    for paper in blend_sorted:
        if len(result) >= top_n:
            break
        if id(paper) not in picked:
            picked.add(id(paper))
            result.append(paper)

    logger.info(
        "Ranked %d papers -> top %d (quality track %d, recency track %d, blend fill %d).",
        len(papers), len(result), q_taken, r_taken, len(result) - q_taken - r_taken,
    )
    return result[:top_n]
