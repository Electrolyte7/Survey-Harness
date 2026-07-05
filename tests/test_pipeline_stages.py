from __future__ import annotations

from pathlib import Path

from src.harness.agents.verifier import VerifierAgent
from src.harness.agents.overview_image import OverviewImageAgent
from src.harness.config import Settings
from src.harness.pipeline import HarnessPipeline
from src.harness.schemas import (
    EvidenceChunk,
    EvidenceLedger,
    FigureCollection,
    FinalSurvey,
    Paper,
    PaperCollection,
    PlanOutput,
    SynthesisOutput,
    VerificationReport,
)
from src.harness.utils.io import read_json

PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR"
    b"\x00\x00\x00\x01\x00\x00\x00\x01\x08\x04\x00\x00\x00\xb5\x1c\x0c\x02"
    b"\x00\x00\x00\x0bIDATx\xdac\xfc\xff\x1f\x00\x03\x03\x02\x00\xef\xbf\xa7\xdb"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)


class FakeSciverseFigureClient:
    def __init__(self) -> None:
        self.markdown = (
            "# Representative Methods\n\n"
            "Fig. 1. World models framework architecture pipeline for latent planning.\n\n"
            "![](dt=2026-05-26/ht=14/framework.png)\n"
        )

    def read_content(self, arguments):
        return {"ok": True, "text": self.markdown}

    def get_resource(self, arguments):
        return {"ok": True, "bytes": PNG_BYTES, "mime_type": "image/png"}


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


def test_figures_mock_generates_figures_and_prerequisites(tmp_path: Path) -> None:
    pipeline = _pipeline(tmp_path)
    stale_dir = tmp_path / "outputs" / "figures"
    stale_dir.mkdir(parents=True)
    stale_image = stale_dir / "stale.png"
    stale_note = stale_dir / "keep.txt"
    stale_image.write_bytes(b"old")
    stale_note.write_text("not an image artifact", encoding="utf-8")

    figures = pipeline.run_figures("World Models")

    output_dir = tmp_path / "outputs"
    assert isinstance(figures, FigureCollection)
    assert figures.figures
    assert any(figure.selected for figure in figures.figures)
    assert (output_dir / "plan.json").exists()
    assert (output_dir / "papers.json").exists()
    assert (output_dir / "evidence.json").exists()
    assert (output_dir / "synthesis.json").exists()
    assert (output_dir / "figures.json").exists()
    assert (output_dir / "figures").is_dir()
    assert not stale_image.exists()
    assert stale_note.exists()


def test_run_figures_writes_sciverse_fallback_metadata(tmp_path: Path) -> None:
    pipeline = _pipeline(tmp_path)
    output_dir = tmp_path / "outputs"
    papers = PaperCollection(
        topic="World Models",
        papers=[
            Paper(
                paper_id="mock_paper_002",
                title="World Model Architectures",
                abstract="A framework architecture and pipeline for learned dynamics.",
                source="sciverse",
                metadata={"raw": {"doc_id": "doc-1"}},
            )
        ],
    )
    evidence = EvidenceLedger(
        topic="World Models",
        evidence=[
            EvidenceChunk(
                evidence_id="evidence_001",
                paper_id="mock_paper_002",
                title="World Model Architectures",
                text="World models use framework architecture and pipeline designs.",
            )
        ],
    )
    synthesis = SynthesisOutput(
        topic="World Models",
        taxonomy=[],
        method_comparison=[
            {
                "method": "World Model Architectures",
                "core_idea": "Architecture.",
                "representative_paper_ids": ["mock_paper_002"],
                "evidence_ids": ["evidence_001"],
            }
        ],
        open_challenges=[],
        section_plan=[],
    )
    from src.harness.utils.io import write_json

    write_json(output_dir / "papers.json", papers.model_dump())
    write_json(output_dir / "evidence.json", evidence.model_dump())
    write_json(output_dir / "synthesis.json", synthesis.model_dump())
    pipeline.figure_agent.force_mock = False
    pipeline.figure_agent.sciverse_client = FakeSciverseFigureClient()

    figures = pipeline.run_figures("World Models")

    payload = read_json(output_dir / "figures.json")
    assert figures.figures
    assert payload["figures"][0]["source"] == "sciverse"
    assert payload["figures"][0]["relevance_score"] > 0
    assert payload["figures"][0]["selected_for_section"] == "Representative Methods"
    assert payload["figures"][0]["reason"]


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


def test_overview_mock_generates_asset_and_inserts_replaceable_block(tmp_path: Path) -> None:
    pipeline = _pipeline(tmp_path)

    overview = pipeline.run_overview("World Models")
    pipeline.run_overview("World Models")

    output_dir = tmp_path / "outputs"
    final_markdown = (output_dir / "final_survey.md").read_text(encoding="utf-8")
    final_json = FinalSurvey.model_validate(read_json(output_dir / "final_survey.json"))
    assert overview.source == "mock"
    assert (output_dir / "overview_image.json").exists()
    assert (output_dir / "overview" / "overview.svg").exists()
    assert final_markdown.count("<!-- overview-image:start -->") == 1
    assert final_markdown.count("<!-- overview-image:end -->") == 1
    assert "overview/overview.svg" in final_markdown
    assert "not generated by GPT Image 2" in final_markdown
    assert final_json.markdown == final_markdown


def test_overview_without_openai_key_is_skipped_without_crashing(tmp_path: Path) -> None:
    pipeline = _pipeline(tmp_path)
    pipeline.overview_image_agent = OverviewImageAgent(
        output_dir=pipeline.settings.output_dir,
        force_mock=False,
        settings=pipeline.settings,
        logger=pipeline.logger,
    )

    overview = pipeline.run_overview("World Models")

    assert overview.source == "skipped"
    assert overview.image_path is None
    assert (tmp_path / "outputs" / "overview_image.json").exists()


def test_all_mock_runs_full_pipeline_and_schema_validation(tmp_path: Path) -> None:
    pipeline = _pipeline(tmp_path)

    final = pipeline.run_all("World Models")

    output_dir = tmp_path / "outputs"
    assert isinstance(final, FinalSurvey)
    assert PlanOutput.model_validate(read_json(output_dir / "plan.json"))
    assert PaperCollection.model_validate(read_json(output_dir / "papers.json"))
    assert EvidenceLedger.model_validate(read_json(output_dir / "evidence.json"))
    assert SynthesisOutput.model_validate(read_json(output_dir / "synthesis.json"))
    assert FigureCollection.model_validate(read_json(output_dir / "figures.json"))
    assert VerificationReport.model_validate(read_json(output_dir / "verification_report.json"))
    final_json = FinalSurvey.model_validate(read_json(output_dir / "final_survey.json"))
    assert (output_dir / "figures").is_dir()
    assert (output_dir / "overview_image.json").exists()
    assert (output_dir / "overview" / "overview.svg").exists()
    final_markdown = (output_dir / "final_survey.md").read_text(encoding="utf-8")
    assert final.markdown == final_markdown
    assert final_json.markdown == final_markdown
    assert "![Survey overview visual abstract](overview/overview.svg)" in final_markdown
    assert "![Figure" in final_markdown
    assert "Source: [P" in final_markdown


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
