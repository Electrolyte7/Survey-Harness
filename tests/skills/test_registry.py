from __future__ import annotations

from src.harness.skills.registry import build_default_skill_manager


def test_default_skill_manager_includes_mineru_and_sciverse_tools() -> None:
    manager = build_default_skill_manager()
    names = {tool["function"]["name"] for tool in manager.openai_tools()}

    assert "mineru_parse_url" in names
    assert "mineru_get_result" in names
    assert "sciverse_semantic_search" in names
    assert "sciverse_read_content" in names
    assert "arxiv_search_papers" in names
    assert "arxiv_get_paper" in names
    assert "arxiv_download_pdf" in names
    assert "survey_plan_queries" in names
    assert "survey_compact_evidence" in names
    assert "survey_build_evidence_registry" in names
    assert "survey_extract_evidence" in names
    assert "survey_screen_records" in names
    assert "survey_synthesize_gaps" in names
    assert "survey_build_literature_matrix" in names
