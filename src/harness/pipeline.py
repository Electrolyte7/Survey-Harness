from __future__ import annotations

import logging

from .agents.planner import PlannerAgent
from .config import Settings, load_settings
from .llm.intern_s2 import InternS2Client
from .llm.mock import MockLLM
from .schemas import PlanOutput
from .utils.io import ensure_dir, write_json
from .utils.logger import setup_logger


class HarnessPipeline:
    def __init__(self, force_mock: bool = False, settings: Settings | None = None) -> None:
        self.settings = settings or load_settings()
        ensure_dir(self.settings.output_dir)
        ensure_dir(self.settings.log_dir)
        self.logger = setup_logger(self.settings.log_dir / "run.log")
        self.llm = self._build_llm(force_mock=force_mock)
        self.planner = PlannerAgent(llm=self.llm, logger=self.logger)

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
