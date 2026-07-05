from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from src.harness.config import Settings
from src.harness.llm.intern_s2 import LLMResponse, LLMToolCall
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




def test_mock_survey_pipeline_can_generate_inline_figure_during_drafting(tmp_path: Path, monkeypatch) -> None:
    settings = Settings(output_dir=tmp_path / "outputs", log_dir=tmp_path / "logs", enable_research_figures=True)

    class DraftingFigureLLM(MockLLM):
        def complete(self, messages, tools=None, **kwargs):
            prompt = next((message["content"] for message in reversed(messages) if message["role"] == "user"), "")
            title_match = re.search(r"SECTION_TITLE:\s*(.+)", prompt)
            section_title = title_match.group(1).strip() if title_match else "Unknown"
            section_id_match = re.search(r"SECTION_ID:\s*(S\d+)", prompt)
            section_id = section_id_match.group(1).strip() if section_id_match else "S00"
            evidence_match = re.search(r"ALLOWED_EVIDENCE_IDS:\s*(.+)", prompt)
            evidence_ids = [item.strip() for item in evidence_match.group(1).split(",") if item.strip()] if evidence_match else []

            if section_title == "Introduction" and not any(message["role"] == "tool" for message in messages):
                arguments = {
                    "prompt": "draw a compact survey figure for the introduction",
                    "filename": "intro-figure.png",
                    "size": "1024x1024",
                }
                return LLMResponse(
                    content="",
                    tool_calls=[
                        LLMToolCall(
                            id="call-1",
                            name="generate_research_figure",
                            arguments_json=json.dumps(arguments, ensure_ascii=False),
                            arguments=arguments,
                            raw={},
                        )
                    ],
                    finish_reason="tool_calls",
                    model="intern-s2-preview",
                    metadata={},
                    raw={},
                )

            figure_paths = []
            for message in messages:
                if message["role"] != "tool":
                    continue
                try:
                    tool_result = json.loads(message["content"])
                except json.JSONDecodeError:
                    continue
                artifact_path = tool_result.get("artifact_path")
                if isinstance(artifact_path, str) and artifact_path:
                    figure_paths.append(artifact_path)

            payload = {
                "section_id": section_id,
                "title": section_title,
                "summary": f"{section_title} summary.",
                "claims": [
                    {
                        "claim_id": f"{section_id}.c1",
                        "text": f"{section_title} is grounded in the available evidence.",
                        "evidence_ids": evidence_ids[:1] or [f"{section_id}.E1"],
                        "confidence": 0.9,
                    }
                ],
                "paragraphs": [
                    {
                        "paragraph_id": f"{section_id}.p1",
                        "text": f"{section_title} is grounded in the available evidence.",
                        "claim_ids": [f"{section_id}.c1"],
                    }
                ],
                "figure_paths": figure_paths if section_title == "Introduction" else [],
            }
            return LLMResponse(
                content=json.dumps(payload, ensure_ascii=False),
                tool_calls=[],
                finish_reason="stop",
                model="intern-s2-preview",
                metadata={},
                raw={},
            )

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
                stage_tags=("survey", "export"),
            ),
            replace=True,
        )

    monkeypatch.setattr(HarnessPipeline, "_register_research_image_skill", fake_register_research_image_skill)

    pipeline = HarnessPipeline(force_mock=True, settings=settings, llm=DraftingFigureLLM())
    result = pipeline.run_survey("World Models", include_research_figure=True)
    run_dir = Path(result.run_manifest.output_dir)
    intro_draft = next(draft for draft in result.section_drafts if draft.title == "Introduction")

    assert intro_draft.figure_paths
    assert result.draft.figure_paths == intro_draft.figure_paths
    figure_path = run_dir / intro_draft.figure_paths[0]
    assert figure_path.exists()
    assert figure_path.read_bytes() == b"fake-image"
    assert "![Figure 1. Introduction]" in result.draft.markdown
    assert result.artifact_index["survey_figure"] == intro_draft.figure_paths[0]
