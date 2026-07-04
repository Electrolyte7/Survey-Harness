from __future__ import annotations

from pathlib import Path

from src.harness.agents.verifier import VerifierAgent
from src.harness.config import Settings
from src.harness.pipeline import HarnessPipeline
from src.harness.schemas import (
    EvidenceChunk,
    EvidenceLedger,
    FinalSurvey,
    Paper,
    PaperCollection,
    PlanOutput,
    SynthesisOutput,
    VerificationReport,
)
from src.harness.utils.io import read_json


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        intern_api_base="https://chat.intern-ai.org.cn",
        intern_api_endpoint="/api/v1/chat/completions",
        intern_api_key=None,
        intern_model="intern-s2-preview",
        intern_timeout=60,
        intern_thinking_mode=True,
        intern_max_retries=3,
        output_dir=tmp_path / "outputs",
        log_dir=tmp_path / "logs",
    )


def _pipeline(tmp_path: Path) -> HarnessPipeline:
    return HarnessPipeline(force_mock=True, settings=_settings(tmp_path))


def test_plan_mock_still_writes_plan_json(tmp_path: Path) -> None:
    pipeline = _pipeline(tmp_path)

    plan = pipeline.run_plan("World Models")

    assert isinstance(plan, PlanOutput)
    assert (tmp_path / "outputs" / "plan.json").exists()
    assert plan.search_queries


def test_read_mock_generates_papers_and_evidence(tmp_path: Path) -> None:
    pipeline = _pipeline(tmp_path)

    papers, evidence = pipeline.run_read("World Models")

    assert papers.papers
    assert evidence.evidence
    assert {item.paper_id for item in evidence.evidence} <= {paper.paper_id for paper in papers.papers}
    assert (tmp_path / "outputs" / "papers.json").exists()
    assert (tmp_path / "outputs" / "evidence.json").exists()


def test_synthesize_mock_generates_synthesis_json(tmp_path: Path) -> None:
    pipeline = _pipeline(tmp_path)

    synthesis = pipeline.run_synthesize("World Models")

    assert isinstance(synthesis, SynthesisOutput)
    assert synthesis.taxonomy
    assert synthesis.method_comparison
    assert synthesis.open_challenges
    assert (tmp_path / "outputs" / "synthesis.json").exists()


def test_write_mock_generates_draft_markdown(tmp_path: Path) -> None:
    pipeline = _pipeline(tmp_path)

    draft = pipeline.run_write("World Models")

    assert "# World Models: A Survey" in draft.markdown
    assert "<!-- evidence:" in draft.markdown
    assert "## References" in draft.markdown
    assert (tmp_path / "outputs" / "survey_draft.md").exists()
    assert (tmp_path / "outputs" / "survey_draft.json").exists()


def test_verify_mock_generates_report_and_verified_markdown(tmp_path: Path) -> None:
    pipeline = _pipeline(tmp_path)

    report = pipeline.run_verify("World Models")

    assert isinstance(report, VerificationReport)
    assert (tmp_path / "outputs" / "verification_report.json").exists()
    assert (tmp_path / "outputs" / "survey_verified.md").exists()


def test_polish_mock_generates_final_survey(tmp_path: Path) -> None:
    pipeline = _pipeline(tmp_path)

    final = pipeline.run_polish("World Models")

    assert isinstance(final, FinalSurvey)
    assert "## Pipeline Overview" not in final.markdown
    assert "```mermaid" not in final.markdown
    assert final.markdown.startswith("# World Models: A Survey")
    assert final.markdown.index("# World Models: A Survey") < final.markdown.index("## Abstract")
    assert final.markdown.index("## Method Comparison") < final.markdown.index("### Method Comparison Table")
    assert final.markdown.index("### Method Comparison Table") < final.markdown.index("## Challenges and Future Directions")
    assert final.markdown.index("## Appendix") < final.markdown.index("### Taxonomy Table")
    assert (tmp_path / "outputs" / "final_survey.md").exists()
    assert (tmp_path / "outputs" / "final_survey.json").exists()


def test_all_mock_runs_full_pipeline_and_schema_validation(tmp_path: Path) -> None:
    pipeline = _pipeline(tmp_path)

    final = pipeline.run_all("World Models")

    output_dir = tmp_path / "outputs"
    assert isinstance(final, FinalSurvey)
    assert PlanOutput.model_validate(read_json(output_dir / "plan.json"))
    assert PaperCollection.model_validate(read_json(output_dir / "papers.json"))
    assert EvidenceLedger.model_validate(read_json(output_dir / "evidence.json"))
    assert SynthesisOutput.model_validate(read_json(output_dir / "synthesis.json"))
    assert VerificationReport.model_validate(read_json(output_dir / "verification_report.json"))
    assert FinalSurvey.model_validate(read_json(output_dir / "final_survey.json"))


def test_verify_detects_missing_evidence_and_invented_citation() -> None:
    papers = PaperCollection(
        topic="World Models",
        papers=[
            Paper(
                paper_id="paper_001",
                title="Known Paper",
                authors=["Alice Known"],
                year=2024,
                source="mock",
            )
        ],
    )
    evidence = EvidenceLedger(
        topic="World Models",
        evidence=[
            EvidenceChunk(
                evidence_id="evidence_001",
                paper_id="paper_001",
                title="Known Paper",
                text="Known support.",
            )
        ],
    )
    markdown = """# Bad Draft

## Abstract
Smith et al. (2020) claims this is solved. <!-- evidence: evidence_999 -->

## Introduction
Claim with a valid paper label [P1]. <!-- evidence: evidence_001 -->

## Background and Problem Definition
Text. <!-- evidence: evidence_001 -->

## Taxonomy of Existing Methods
Text. <!-- evidence: evidence_001 -->

## Representative Methods
Text. <!-- evidence: evidence_001 -->

## Method Comparison
Text. <!-- evidence: evidence_001 -->

## Challenges and Future Directions
Text. <!-- evidence: evidence_001 -->

## Conclusion
Text. <!-- evidence: evidence_001 -->

## References
- [P1] Alice Known. Known Paper. 2024; source: mock.
"""

    report, _ = VerifierAgent().verify("World Models", markdown, papers, evidence)

    assert report.passed is False
    assert "evidence_999" in {issue.message.split(": ")[-1].rstrip(".") for issue in report.issues}
    assert any("Smith et al. (2020)" in issue.message for issue in report.issues)
