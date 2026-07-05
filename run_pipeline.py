from __future__ import annotations

import argparse
import json
import os
import sys

from src.harness.judge_eval import JudgeError, evaluate_and_write_survey_artifacts
from src.harness.pipeline import HarnessPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the survey harness pipeline.")
    parser.add_argument("--topic", default="World Models", help="Academic topic to plan for.")
    parser.add_argument("--stage", default="plan", help="Pipeline stage to run.")
    parser.add_argument("--mock", action="store_true", help="Use MockLLM instead of Intern-S2 API.")
    parser.add_argument("--judge", action="store_true", help="Run gpt-5.5 LLM-as-judge after the task writes artifacts.")
    parser.add_argument("--no-judge", action="store_true", help="Disable automatic judge even when JUDGE_AUTO_EVAL=1.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.stage != "plan":
        print(f"Stage '{args.stage}' is not supported yet. Only 'plan' is available.")
        return 0

    pipeline = HarnessPipeline(force_mock=args.mock)
    plan = pipeline.run_plan(topic=args.topic)
    print(json.dumps(plan.model_dump(), indent=2, ensure_ascii=False))
    if _should_run_judge(args):
        try:
            result = evaluate_and_write_survey_artifacts(
                run_dir=pipeline.settings.output_dir,
                topic=args.topic,
            )
            print(f"Judge report: {pipeline.settings.output_dir / 'judge_report.md'}")
            print(json.dumps(result.get("judge", {}), indent=2, ensure_ascii=False))
        except JudgeError as exc:
            print(f"Judge evaluation failed: {exc}", file=sys.stderr)
            return 2
    return 0


def _should_run_judge(args: argparse.Namespace) -> bool:
    if args.no_judge:
        return False
    if args.judge:
        return True
    return os.getenv("JUDGE_AUTO_EVAL", "").strip().lower() in {"1", "true", "yes", "on"}


if __name__ == "__main__":
    sys.exit(main())
