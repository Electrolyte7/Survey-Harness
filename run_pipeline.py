from __future__ import annotations

import argparse
import json
import sys

from src.harness.pipeline import HarnessPipeline

STAGES = {"plan", "read", "synthesize", "figures", "write", "verify", "polish", "overview", "all"}
STAGE_ORDER = ["plan", "read", "synthesize", "figures", "write", "verify", "polish", "overview"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the survey harness pipeline.")
    parser.add_argument("--topic", default="World Models", help="Academic topic to plan for.")
    parser.add_argument("--stage", default="plan", choices=sorted(STAGES), help="Pipeline stage to run.")
    parser.add_argument("--mock", action="store_true", help="Use MockLLM instead of Intern-S2 API.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    pipeline = HarnessPipeline(force_mock=args.mock)
    result = _run_stage(pipeline, args.topic, args.stage)
    if hasattr(result, "model_dump"):
        print(json.dumps(result.model_dump(), indent=2, ensure_ascii=False))
    elif isinstance(result, dict):
        print(
            json.dumps(
                {
                    key: value.model_dump() if hasattr(value, "model_dump") else value
                    for key, value in result.items()
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    print(_output_summary(args.stage), file=sys.stderr)
    return 0


def _run_stage(pipeline: HarnessPipeline, topic: str, stage: str):
    if stage == "all":
        result = None
        final_result = None
        total = len(STAGE_ORDER)
        for index, stage_name in enumerate(STAGE_ORDER, start=1):
            _print_progress(index, total, stage_name, "start")
            result = _run_single_stage(pipeline, topic, stage_name)
            if stage_name == "polish":
                final_result = result
            if stage_name == "overview" and final_result is not None and hasattr(pipeline, "settings"):
                final_path = pipeline.settings.output_dir / "final_survey.json"
                if final_path.exists():
                    from src.harness.schemas import FinalSurvey
                    from src.harness.utils.io import read_json

                    final_result = FinalSurvey.model_validate(read_json(final_path))
            _print_progress(index, total, stage_name, "done")
        return final_result or result

    _print_progress(1, 1, stage, "start")
    result = _run_single_stage(pipeline, topic, stage)
    _print_progress(1, 1, stage, "done")
    return result


def _run_single_stage(pipeline: HarnessPipeline, topic: str, stage: str):
    if stage == "plan":
        return pipeline.run_plan(topic=topic)
    if stage == "read":
        papers, evidence = pipeline.run_read(topic=topic)
        return {"papers": papers, "evidence": evidence}
    if stage == "synthesize":
        return pipeline.run_synthesize(topic=topic)
    if stage == "figures":
        return pipeline.run_figures(topic=topic)
    if stage == "write":
        return pipeline.run_write(topic=topic)
    if stage == "verify":
        return pipeline.run_verify(topic=topic)
    if stage == "polish":
        return pipeline.run_polish(topic=topic)
    if stage == "overview":
        return pipeline.run_overview(topic=topic)
    raise ValueError(f"Unsupported stage: {stage}")


def _print_progress(index: int, total: int, stage: str, state: str) -> None:
    suffix = "..." if state == "start" else " done"
    print(f"[{index}/{total}] {stage}{suffix}", file=sys.stderr, flush=True)


def _output_summary(stage: str) -> str:
    outputs = {
        "plan": ["outputs/plan.json"],
        "read": ["outputs/papers.json", "outputs/evidence.json"],
        "synthesize": ["outputs/synthesis.json"],
        "figures": ["outputs/figures.json", "outputs/figures/"],
        "write": ["outputs/survey_draft.md", "outputs/survey_draft.json"],
        "verify": ["outputs/verification_report.json", "outputs/survey_verified.md"],
        "polish": ["outputs/final_survey.md", "outputs/final_survey.json"],
        "overview": ["outputs/overview_image.json", "outputs/overview/overview.png or outputs/overview/overview.svg"],
        "all": [
            "outputs/plan.json",
            "outputs/papers.json",
            "outputs/evidence.json",
            "outputs/synthesis.json",
            "outputs/figures.json",
            "outputs/figures/",
            "outputs/survey_draft.md",
            "outputs/survey_draft.json",
            "outputs/verification_report.json",
            "outputs/survey_verified.md",
            "outputs/final_survey.md",
            "outputs/final_survey.json",
            "outputs/overview_image.json",
            "outputs/overview/overview.png or outputs/overview/overview.svg",
        ],
    }[stage]
    return "Wrote:\n" + "\n".join(f"- {path}" for path in outputs)


if __name__ == "__main__":
    sys.exit(main())
