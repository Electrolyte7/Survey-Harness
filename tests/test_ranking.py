from __future__ import annotations

from src.harness.config import Settings
from src.harness.ranking import rank_papers
from src.harness.schemas import PaperRef


def _settings(**over):
    base = dict(
        intern_api_base="x", intern_api_endpoint="/api/v1/chat/completions", intern_api_key=None,
        intern_model="m", intern_timeout=60, intern_thinking_mode=False, intern_max_retries=3,
        output_dir=None, log_dir=None,
    )
    base.update(over)
    return Settings(**base)


def test_two_track_keeps_both_landmark_and_fresh() -> None:
    # An old, highly-cited landmark AND a brand-new zero-citation paper must both
    # survive the top-N cut — the core "兼具质量与时效性" guarantee.
    papers = [
        PaperRef(paper_id="landmark", year=2018, citation_count=8000, venue="NeurIPS", matched_queries=["q"]),
        PaperRef(paper_id="fresh", year=2026, citation_count=0, venue="arXiv", matched_queries=["q"]),
    ] + [
        PaperRef(paper_id=f"mid{i}", year=2022, citation_count=20, venue="arXiv", matched_queries=["q"])
        for i in range(10)
    ]
    ranked = rank_papers(papers, settings=_settings(), top_n=5, now_year=2026)
    ids = {p.paper_id for p in ranked}
    assert "landmark" in ids
    assert "fresh" in ids
    assert len(ranked) == 5


def test_scores_are_stored_on_papers() -> None:
    papers = [PaperRef(paper_id="p", year=2024, citation_count=100, venue="ICML", matched_queries=["q"])]
    rank_papers(papers, settings=_settings(), top_n=5, now_year=2026)
    p = papers[0]
    assert p.recency_score is not None and 0.0 <= p.recency_score <= 1.0
    assert p.quality_score is not None and 0.0 <= p.quality_score <= 1.0
    assert 0.0 <= p.score <= 1.0


def test_recency_decays_with_age() -> None:
    new = PaperRef(paper_id="new", year=2026, matched_queries=["q"])
    old = PaperRef(paper_id="old", year=2016, matched_queries=["q"])
    rank_papers([new, old], settings=_settings(), top_n=2, now_year=2026)
    assert new.recency_score > old.recency_score


def test_citation_velocity_beats_raw_count() -> None:
    # A recent paper with fewer total cites but high velocity should out-quality
    # an old paper with more total cites but low velocity.
    recent_fast = PaperRef(paper_id="fast", year=2025, citation_count=60, venue="arXiv", matched_queries=["q"])
    old_slow = PaperRef(paper_id="slow", year=2010, citation_count=200, venue="arXiv", matched_queries=["q"])
    rank_papers([recent_fast, old_slow], settings=_settings(), top_n=2, now_year=2026)
    assert recent_fast.quality_score > old_slow.quality_score  # 60/1 vs 200/16


def test_no_citations_falls_back_to_proxy() -> None:
    peer = PaperRef(paper_id="peer", year=2024, venue="NeurIPS", doi="10.1/x", matched_queries=["q", "q2"])
    preprint = PaperRef(paper_id="pre", year=2024, venue="arXiv", matched_queries=["q"])
    rank_papers([peer, preprint], settings=_settings(), top_n=2, now_year=2026)
    assert peer.citation_count is None and preprint.citation_count is None
    assert peer.quality_score > preprint.quality_score  # venue/peer-review proxy
