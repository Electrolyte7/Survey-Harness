from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace

from src.harness.config import load_settings
from src.harness.pipeline import HarnessPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the survey harness pipeline.")
    parser.add_argument("--topic", default="World Models", help="Academic topic to plan for.")
    parser.add_argument("--stage", default="survey", help="Pipeline stage to run: plan, survey, or full.")
    parser.add_argument("--mock", action="store_true", help="Use MockLLM instead of Intern-S2 API.")
    parser.add_argument("--figure", action="store_true", help="Generate an optional research figure.")
    parser.add_argument("--memory", action=argparse.BooleanOptionalAction, default=None, help="Enable the local memory index.")
    parser.add_argument("--review", action=argparse.BooleanOptionalAction, default=None, help="Enable bounded writer/critic/verifier refinement.")
    parser.add_argument("--require-real-api", action="store_true", help="Disable mock fallbacks and require live services.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    stage = args.stage.strip().lower()
    settings = load_settings()
    overrides: dict[str, object] = {}
    if args.require_real_api:
        overrides["allow_mock_fallback"] = False
    if args.memory is not None:
        overrides["enable_memory"] = args.memory
    if args.review is not None:
        overrides["enable_review_loop"] = args.review
    settings = replace(settings, **overrides)
    pipeline = HarnessPipeline(force_mock=args.mock and not args.require_real_api, settings=settings)

    if stage == "plan":
        plan = pipeline.run_plan(topic=args.topic)
        print(json.dumps(plan.model_dump(), indent=2, ensure_ascii=False))
        return 0

    if stage in {"survey", "full"}:
        result = pipeline.run_survey(
            topic=args.topic,
            include_research_figure=args.figure,
            include_review_loop=args.review,
        )
        summary = {
            "run_id": result.run_manifest.run_id,
            "output_dir": result.run_manifest.output_dir,
            "artifact_index": result.artifact_index,
            "audit_summary": result.draft.audit_summary,
            "word_count": result.draft.word_count,
            "format_version": result.draft.format_version,
            "figure_paths": result.draft.figure_paths,
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    print(f"Stage '{args.stage}' is not supported. Use 'plan', 'survey', or 'full'.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
