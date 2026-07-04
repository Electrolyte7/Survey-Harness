from __future__ import annotations

import argparse
import json
import sys

from src.harness.pipeline import HarnessPipeline

STAGES = {"plan", "read", "synthesize", "write", "verify", "polish", "all"}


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
    if stage == "plan":
        return pipeline.run_plan(topic=topic)
    if stage == "read":
        papers, evidence = pipeline.run_read(topic=topic)
        return {"papers": papers, "evidence": evidence}
    if stage == "synthesize":
        return pipeline.run_synthesize(topic=topic)
    if stage == "write":
        return pipeline.run_write(topic=topic)
    if stage == "verify":
        return pipeline.run_verify(topic=topic)
    if stage == "polish":
        return pipeline.run_polish(topic=topic)
    if stage == "all":
        return pipeline.run_all(topic=topic)
    raise ValueError(f"Unsupported stage: {stage}")


def _output_summary(stage: str) -> str:
    outputs = {
        "plan": ["outputs/plan.json"],
        "read": ["outputs/papers.json", "outputs/evidence.json"],
        "synthesize": ["outputs/synthesis.json"],
        "write": ["outputs/survey_draft.md", "outputs/survey_draft.json"],
        "verify": ["outputs/verification_report.json", "outputs/survey_verified.md"],
        "polish": ["outputs/final_survey.md", "outputs/final_survey.json"],
        "all": [
            "outputs/plan.json",
            "outputs/papers.json",
            "outputs/evidence.json",
            "outputs/synthesis.json",
            "outputs/survey_draft.md",
            "outputs/survey_draft.json",
            "outputs/verification_report.json",
            "outputs/survey_verified.md",
            "outputs/final_survey.md",
            "outputs/final_survey.json",
        ],
    }[stage]
    return "Wrote:\n" + "\n".join(f"- {path}" for path in outputs)


if __name__ == "__main__":
    sys.exit(main())
