from __future__ import annotations

import logging

from .agents.figures import FigureAgent
from .agents.overview_image import OverviewImageAgent, insert_overview_image_block
from .agents.polisher import PolisherAgent
from .agents.planner import PlannerAgent
from .agents.reader import ReaderAgent
from .agents.synthesizer import SynthesizerAgent
from .agents.verifier import VerifierAgent
from .agents.writer import WriterAgent
from .config import Settings, load_settings
from .llm.intern_s2 import InternS2Client
from .llm.mock import MockLLM
from .schemas import (
    EvidenceLedger,
    FigureCollection,
    FinalSurvey,
    OverviewImage,
    PaperCollection,
    PlanOutput,
    SurveyDraft,
    SynthesisOutput,
    VerificationReport,
)
from .utils.io import ensure_dir, read_json, write_json
from .utils.logger import setup_logger


class HarnessPipeline:
    def __init__(self, force_mock: bool = False, settings: Settings | None = None) -> None:
        self.settings = settings or load_settings()
        ensure_dir(self.settings.output_dir)
        ensure_dir(self.settings.log_dir)
        self.logger = setup_logger(self.settings.log_dir / "run.log")
        self.force_mock = force_mock
        self.llm = self._build_llm(force_mock=force_mock)
        use_stage_llm = not force_mock and not isinstance(self.llm, MockLLM)
        self.planner = PlannerAgent(llm=self.llm, logger=self.logger)
        self.reader = ReaderAgent(logger=self.logger, force_mock=force_mock)
        self.synthesizer = SynthesizerAgent(llm=self.llm, logger=self.logger, use_llm=use_stage_llm)
        self.figure_agent = FigureAgent(
            output_dir=self.settings.output_dir,
            force_mock=force_mock,
            logger=self.logger,
        )
        self.writer = WriterAgent(llm=self.llm, logger=self.logger, use_llm=use_stage_llm)
        self.verifier = VerifierAgent(llm=self.llm, logger=self.logger, use_llm=use_stage_llm)
        self.polisher = PolisherAgent(logger=self.logger, output_dir=self.settings.output_dir)
        self.overview_image_agent = OverviewImageAgent(
            output_dir=self.settings.output_dir,
            force_mock=force_mock,
            settings=self.settings,
            logger=self.logger,
        )

    def _build_llm(self, force_mock: bool):
        if force_mock:
            self.logger.info("Using MockLLM because --mock was provided.")
            return MockLLM()
        if not self.settings.intern_api_key:
            self.logger.info("Using MockLLM because INTERN_API_KEY is not set.")
            return MockLLM()
        self.logger.info("Using InternS2Client.")
        return InternS2Client(settings=self.settings)

    def run_plan(self, topic: str) -> PlanOutput:
        self.logger.info("Starting plan stage for topic: %s", topic)
        plan = self.planner.plan(topic=topic)
        output_path = self.settings.output_dir / "plan.json"
        write_json(output_path, plan.model_dump())
        self.logger.info("Saved plan output to %s", output_path)
        return plan

    def run_read(self, topic: str) -> tuple[PaperCollection, EvidenceLedger]:
        self.logger.info("Starting read stage for topic: %s", topic)
        plan = self._load_or_run_plan(topic)
        papers, evidence = self.reader.read(plan)
        write_json(self.settings.output_dir / "papers.json", papers.model_dump())
        write_json(self.settings.output_dir / "evidence.json", evidence.model_dump())
        self.logger.info("Saved read outputs to papers.json and evidence.json")
        return papers, evidence

    def run_synthesize(self, topic: str) -> SynthesisOutput:
        self.logger.info("Starting synthesize stage for topic: %s", topic)
        plan = self._load_or_run_plan(topic)
        papers, evidence = self._load_or_run_read(topic)
        synthesis = self.synthesizer.synthesize(plan, papers, evidence)
        write_json(self.settings.output_dir / "synthesis.json", synthesis.model_dump())
        self.logger.info("Saved synthesis output to synthesis.json")
        return synthesis

    def run_figures(self, topic: str) -> FigureCollection:
        self.logger.info("Starting figures stage for topic: %s", topic)
        papers, evidence = self._load_or_run_read(topic)
        synthesis = self._load_or_run_synthesis(topic)
        self.figure_agent.clear_figures_dir()
        figures = self.figure_agent.extract_and_select(topic, papers, evidence, synthesis)
        write_json(self.settings.output_dir / "figures.json", figures.model_dump())
        self.logger.info("Saved figure output to figures.json")
        return figures

    def run_write(self, topic: str) -> SurveyDraft:
        self.logger.info("Starting write stage for topic: %s", topic)
        self._load_or_run_plan(topic)
        papers, evidence = self._load_or_run_read(topic)
        synthesis = self._load_or_run_synthesis(topic)
        draft = self.writer.write(topic, papers, evidence, synthesis)
        (self.settings.output_dir / "survey_draft.md").write_text(draft.markdown, encoding="utf-8")
        write_json(self.settings.output_dir / "survey_draft.json", draft.model_dump())
        self.logger.info("Saved draft outputs to survey_draft.md and survey_draft.json")
        return draft

    def run_verify(self, topic: str) -> VerificationReport:
        self.logger.info("Starting verify stage for topic: %s", topic)
        papers, evidence = self._load_or_run_read(topic)
        draft = self._load_or_run_draft(topic)
        report, verified_markdown = self.verifier.verify(topic, draft.markdown, papers, evidence)
        write_json(self.settings.output_dir / "verification_report.json", report.model_dump())
        (self.settings.output_dir / "survey_verified.md").write_text(verified_markdown, encoding="utf-8")
        self.logger.info("Saved verification outputs to verification_report.json and survey_verified.md")
        return report

    def run_polish(self, topic: str) -> FinalSurvey:
        self.logger.info("Starting polish stage for topic: %s", topic)
        papers = self._load_or_run_read(topic)[0]
        synthesis = self._load_or_run_synthesis(topic)
        report = self._load_or_run_verification(topic)
        figures = self._load_figures_optional()
        verified_path = self.settings.output_dir / "survey_verified.md"
        verified_markdown = verified_path.read_text(encoding="utf-8")
        final = self.polisher.polish(topic, verified_markdown, report, synthesis, papers, figures=figures)
        (self.settings.output_dir / "final_survey.md").write_text(final.markdown, encoding="utf-8")
        write_json(self.settings.output_dir / "final_survey.json", final.model_dump())
        self.logger.info("Saved final outputs to final_survey.md and final_survey.json")
        return final

    def run_overview(self, topic: str) -> OverviewImage:
        self.logger.info("Starting overview stage for topic: %s", topic)
        self._load_or_run_figures(topic)
        papers = self._load_or_run_read(topic)[0]
        synthesis = self._load_or_run_synthesis(topic)
        report = self._load_or_run_verification(topic)
        figures = self._load_figures_optional()
        final = self._load_or_run_final(topic)
        final_markdown_path = self.settings.output_dir / "final_survey.md"
        final_markdown = final_markdown_path.read_text(encoding="utf-8")
        overview = self.overview_image_agent.generate(
            topic=topic,
            final_markdown=final_markdown,
            synthesis=synthesis,
            papers=papers,
            figures=figures,
            verification_report=report,
        )
        if overview.image_path:
            updated_markdown = insert_overview_image_block(final_markdown, overview)
            final_markdown_path.write_text(updated_markdown, encoding="utf-8")
            final = final.model_copy(
                update={
                    "markdown": updated_markdown,
                    "artifacts": {
                        **final.artifacts,
                        "overview_image": "overview_image.json",
                        "overview_prompt": overview.prompt_path or "",
                        "overview_asset": overview.image_path,
                    },
                }
            )
            overview = overview.model_copy(update={"inserted": True})
            write_json(self.settings.output_dir / "final_survey.json", final.model_dump())
        else:
            overview = overview.model_copy(update={"inserted": False})
        write_json(self.settings.output_dir / "overview_image.json", overview.model_dump())
        self.logger.info("Saved overview output to overview_image.json")
        return overview

    def run_all(self, topic: str) -> FinalSurvey:
        self.run_plan(topic)
        self.run_read(topic)
        self.run_synthesize(topic)
        self.run_figures(topic)
        self.run_write(topic)
        self.run_verify(topic)
        final = self.run_polish(topic)
        self.run_overview(topic)
        final_path = self.settings.output_dir / "final_survey.json"
        if final_path.exists():
            return FinalSurvey.model_validate(read_json(final_path))
        return final

    def _load_or_run_plan(self, topic: str) -> PlanOutput:
        path = self.settings.output_dir / "plan.json"
        if not path.exists():
            self.logger.info("plan.json missing; running plan stage.")
            return self.run_plan(topic)
        return PlanOutput.model_validate(read_json(path))

    def _load_or_run_read(self, topic: str) -> tuple[PaperCollection, EvidenceLedger]:
        papers_path = self.settings.output_dir / "papers.json"
        evidence_path = self.settings.output_dir / "evidence.json"
        if not papers_path.exists() or not evidence_path.exists():
            self.logger.info("Read outputs missing; running read stage.")
            return self.run_read(topic)
        return (
            PaperCollection.model_validate(read_json(papers_path)),
            EvidenceLedger.model_validate(read_json(evidence_path)),
        )

    def _load_or_run_synthesis(self, topic: str) -> SynthesisOutput:
        path = self.settings.output_dir / "synthesis.json"
        if not path.exists():
            self.logger.info("synthesis.json missing; running synthesize stage.")
            return self.run_synthesize(topic)
        return SynthesisOutput.model_validate(read_json(path))

    def _load_or_run_figures(self, topic: str) -> FigureCollection:
        path = self.settings.output_dir / "figures.json"
        if not path.exists():
            self.logger.info("figures.json missing; running figures stage.")
            return self.run_figures(topic)
        return FigureCollection.model_validate(read_json(path))

    def _load_figures_optional(self) -> FigureCollection | None:
        path = self.settings.output_dir / "figures.json"
        if not path.exists():
            self.logger.warning("figures.json missing; skipping figure insertion.")
            return None
        try:
            return FigureCollection.model_validate(read_json(path))
        except Exception as exc:
            self.logger.warning("Could not load figures.json; skipping figure insertion: %s", exc)
            return None

    def _load_or_run_draft(self, topic: str) -> SurveyDraft:
        path = self.settings.output_dir / "survey_draft.json"
        markdown_path = self.settings.output_dir / "survey_draft.md"
        if not path.exists() or not markdown_path.exists():
            self.logger.info("Draft outputs missing; running write stage.")
            return self.run_write(topic)
        draft = SurveyDraft.model_validate(read_json(path))
        if not draft.markdown:
            draft = draft.model_copy(update={"markdown": markdown_path.read_text(encoding="utf-8")})
        return draft

    def _load_or_run_verification(self, topic: str) -> VerificationReport:
        report_path = self.settings.output_dir / "verification_report.json"
        verified_path = self.settings.output_dir / "survey_verified.md"
        if not report_path.exists() or not verified_path.exists():
            self.logger.info("Verification outputs missing; running verify stage.")
            return self.run_verify(topic)
        return VerificationReport.model_validate(read_json(report_path))

    def _load_or_run_final(self, topic: str) -> FinalSurvey:
        path = self.settings.output_dir / "final_survey.json"
        markdown_path = self.settings.output_dir / "final_survey.md"
        if not path.exists() or not markdown_path.exists():
            self.logger.info("Final survey missing; running polish stage.")
            return self.run_polish(topic)
        final = FinalSurvey.model_validate(read_json(path))
        if not final.markdown:
            final = final.model_copy(update={"markdown": markdown_path.read_text(encoding="utf-8")})
        return final
