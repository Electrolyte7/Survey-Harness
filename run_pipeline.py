from __future__ import annotations

import argparse
import json
import sys

from src.harness.pipeline import HarnessPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the survey harness pipeline.")
    parser.add_argument("--topic", default="World Models", help="Academic topic to plan for.")
    parser.add_argument("--stage", default="plan", help="Pipeline stage to run.")
    parser.add_argument("--mock", action="store_true", help="Use MockLLM instead of Intern-S2 API.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.stage != "plan":
        print(f"Stage '{args.stage}' is not supported yet. Only 'plan' is available.")
        return 0

    pipeline = HarnessPipeline(force_mock=args.mock)
    plan = pipeline.run_plan(topic=args.topic)
    print(json.dumps(plan.model_dump(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
