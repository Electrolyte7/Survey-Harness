from __future__ import annotations

from pathlib import Path

import pytest

from src.harness.config import Settings
from src.harness.llm.mock import MockLLM
from src.harness.pipeline import HarnessPipeline
from src.harness.skills.manager import SkillManager
from src.harness.skills.types import ToolSpec


def test_mock_survey_pipeline_writes_complete_run(tmp_path: Path) -> None:
    settings = Settings(output_dir=tmp_path / "outputs", log_dir=tmp_path / "logs")
    pipeline = HarnessPipeline(force_mock=True, settings=settings, llm=MockLLM())

    result = pipeline.run_survey("World Models")
    run_dir = Path(result.run_manifest.output_dir)

    assert run_dir.exists()
    expected_files = [
        "plan.json",
        "retrieval_results.json",
        "evidence_cards.json",
        "references.json",
        "references.bib",
        "references.csl.json",
        "citation-map.json",
        "citation-resolver.json",
        "citation_audit_findings.json",
        "section_plans.json",
        "section_drafts.json",
        "audit_findings.json",
        "survey.md",
        "survey_summary.json",
        "skills_manifest.json",
        "run_manifest.json",
    ]
    for filename in expected_files:
        assert (run_dir / filename).exists(), filename

    markdown = result.draft.markdown
    assert markdown.startswith("# World Models")
    assert "## Abstract" in markdown
    assert "## Keywords" in markdown
    assert "## 1. Introduction" in markdown
    assert "## 2. Survey Methodology" in markdown
    assert "## 6. Conclusion" in markdown
    assert "## References" in markdown
    assert "### Evidence Appendix" in markdown
    assert result.draft.abstract
    assert result.draft.keywords
    assert result.draft.figure_paths == []
    assert result.draft.format_version == settings.survey_output_format
    assert result.run_manifest.skill_manifest_path == "skills_manifest.json"
    assert result.run_manifest.bibliography_style == "author-year"
    assert result.run_manifest.memory_enabled is False
    assert result.run_manifest.review_enabled is False
    assert result.citation_records
    assert result.citation_mentions
    assert result.citation_audit_findings is not None
    assert result.artifact_index["survey"] == "survey.md"
    assert result.skill_manifest.entries
    assert any(entry.call_count >= 0 for entry in result.skill_manifest.entries)
    assert result.draft.audit_summary["supported"] >= 0



def test_mock_survey_pipeline_writes_memory_artifacts(tmp_path: Path) -> None:
    settings = Settings(
        output_dir=tmp_path / "outputs",
        log_dir=tmp_path / "logs",
        enable_memory=True,
        memory_dir=tmp_path / "memory",
    )
    pipeline = HarnessPipeline(force_mock=True, settings=settings, llm=MockLLM())

    result = pipeline.run_survey("World Models")
    run_dir = Path(result.run_manifest.output_dir)

    assert result.run_manifest.memory_enabled is True
    expected_files = [
        "memory_context.json",
        "memory_snapshot.json",
        "memory_summary.json",
        "evidence_memory.json",
        "paper_memory.json",
        "concept_memory.json",
        "section_memory.json",
        "audit_trail.json",
    ]
    for filename in expected_files:
        assert (run_dir / filename).exists(), filename
    assert settings.memory_dir.exists()


def test_mock_survey_pipeline_can_run_review_loop(tmp_path: Path) -> None:
    from types import SimpleNamespace

    class ReviewMockLLM(MockLLM):
        def complete(self, messages, tools):
            return SimpleNamespace(content="APPROVE", tool_calls=[])

    settings = Settings(
        output_dir=tmp_path / "outputs",
        log_dir=tmp_path / "logs",
        enable_review_loop=True,
    )
    pipeline = HarnessPipeline(force_mock=True, settings=settings, llm=ReviewMockLLM())

    result = pipeline.run_survey("World Models", include_review_loop=True)
    run_dir = Path(result.run_manifest.output_dir)

    assert result.run_manifest.review_enabled is True
    assert (run_dir / "review_transcript.json").exists()


def test_live_mode_disables_mock_retrieval_fallback(tmp_path: Path) -> None:
    settings = Settings(
        output_dir=tmp_path / "outputs",
        log_dir=tmp_path / "logs",
        allow_mock_fallback=False,
    )
    pipeline = HarnessPipeline(force_mock=False, settings=settings, llm=MockLLM(), skill_manager=SkillManager())

    pipeline.skill_manager.register_tool(
        ToolSpec(
            name="sciverse_semantic_search",
            description="Empty live retrieval stub.",
            parameters={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
            handler=lambda args: {"ok": True, "hits": []},
            group="retrieval",
            stage_tags=("retrieve",),
        )
    )
    pipeline.skill_manager.register_tool(
        ToolSpec(
            name="sciverse_search_papers",
            description="Empty live metadata search stub.",
            parameters={"type": "object", "properties": {"query": {"type": "string"}}},
            handler=lambda args: {"ok": True, "hits": []},
            group="retrieval",
            stage_tags=("retrieve",),
        )
    )

    with pytest.raises(RuntimeError, match="Sciverse retrieval failed"):
        pipeline.run_survey("World Models")




def test_mock_survey_pipeline_can_generate_optional_figure(tmp_path: Path, monkeypatch) -> None:
    settings = Settings(output_dir=tmp_path / "outputs", log_dir=tmp_path / "logs", enable_research_figures=True)
    pipeline = HarnessPipeline(force_mock=True, settings=settings, llm=MockLLM())

    def fake_register_research_image_skill(self: HarnessPipeline, run_dir: Path) -> None:
        def handler(arguments: dict[str, object]) -> dict[str, object]:
            figures_dir = run_dir / "figures"
            figures_dir.mkdir(parents=True, exist_ok=True)
            filename = str(arguments.get("filename") or "research-figure.png")
            path = figures_dir / filename
            path.write_bytes(b"fake-image")
            return {
                "ok": True,
                "artifact_path": str(path),
                "mime_type": "image/png",
                "bytes": len(b"fake-image"),
                "model": "gpt-image-2",
                "response_model": "gpt-5.5",
            }

        self.skill_manager.register_tool(
            ToolSpec(
                name="generate_research_figure",
                description="Generate a publication-style scientific figure.",
                parameters={
                    "type": "object",
                    "properties": {"prompt": {"type": "string"}, "filename": {"type": "string"}},
                    "required": ["prompt"],
                },
                handler=handler,
                group="visualization",
                stage_tags=("export",),
            ),
            replace=True,
        )

    monkeypatch.setattr(HarnessPipeline, "_register_research_image_skill", fake_register_research_image_skill)

    result = pipeline.run_survey("World Models", include_research_figure=True)
    run_dir = Path(result.run_manifest.output_dir)

    assert result.draft.figure_paths
    figure_path = run_dir / result.draft.figure_paths[0]
    assert figure_path.exists()
    assert figure_path.read_bytes() == b"fake-image"
    assert result.artifact_index["survey_figure"] == result.draft.figure_paths[0]
