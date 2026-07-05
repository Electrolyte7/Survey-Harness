from __future__ import annotations

import argparse
import json
import os
import sys

STAGES = ["plan", "discover", "cards", "taxonomy", "write", "verify", "render", "all"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the evidence-grounded survey harness.")
    parser.add_argument("--topic", default="World Models", help="Academic topic to survey.")
    parser.add_argument("--stage", default="all", choices=STAGES, help="Pipeline stage to run.")
    parser.add_argument("--mock", action="store_true", help="Force MockLLM instead of Intern-S2.")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Fully offline: bundled fixture papers + MockLLM (no API keys needed).",
    )
    parser.add_argument(
        "--inject-false-claim",
        action="store_true",
        help="Plant a deliberately unsupported claim to demo the citation verifier.",
    )
    parser.add_argument("--lang", default=None, help="Survey prose language for the live LLM (e.g. en, zh).")
    parser.add_argument(
        "--source",
        default=None,
        choices=["sciverse", "arxiv", "both"],
        help="Discovery paper source (default: both). Ignored in --offline (fixture).",
    )
    parser.add_argument(
        "--arxiv-fulltext",
        action="store_true",
        help="Parse arXiv PDFs via MinerU into full-text evidence (slower; else abstract-only).",
    )
    parser.add_argument("--judge", action="store_true", help="Run LLM-as-judge after report artifacts are produced.")
    parser.add_argument("--no-judge", action="store_true", help="Disable automatic judge even when JUDGE_AUTO_EVAL=1.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.lang:
        os.environ["SURVEY_LANG"] = args.lang
    if args.source:
        os.environ["SURVEY_SOURCE"] = args.source
    if args.arxiv_fulltext:
        os.environ["ARXIV_FULLTEXT_EVIDENCE"] = "true"

    # Import after env is set so load_settings() picks up SURVEY_LANG.
    from src.harness.pipeline import HarnessPipeline

    pipeline = HarnessPipeline(force_mock=args.mock, offline=args.offline)
    topic = args.topic

    if args.stage == "all":
        paths = pipeline.run_all(topic, inject_false_claim=args.inject_false_claim)
        print(json.dumps(paths, indent=2, ensure_ascii=False))
        if _should_run_judge(args) and not _run_judge_for_paths(paths, topic):
            return 2
        print(f"\nOpen the report:  {paths['html']}")
        return 0

    if args.stage == "plan":
        _dump(pipeline.run_plan(topic))
    elif args.stage == "discover":
        _dump(pipeline.run_discover(topic))
    elif args.stage == "cards":
        cards, evidences = pipeline.run_cards(topic)
        print(f"Wrote {len(cards.cards)} cards and {len(evidences)} evidence rows.")
        _dump(cards)
    elif args.stage == "taxonomy":
        _dump(pipeline.run_taxonomy(topic))
    elif args.stage == "write":
        _dump(pipeline.run_write(topic, inject_false_claim=args.inject_false_claim))
    elif args.stage == "verify":
        verified = pipeline.run_verify(topic)
        print(json.dumps(verified.summary, indent=2, ensure_ascii=False))
    elif args.stage == "render":
        paths = pipeline.run_render(topic)
        print(json.dumps(paths, indent=2, ensure_ascii=False))
        if _should_run_judge(args) and not _run_judge_for_paths(paths, topic):
            return 2
    return 0


def _dump(model) -> None:
    print(json.dumps(model.model_dump(), indent=2, ensure_ascii=False))


def _should_run_judge(args: argparse.Namespace) -> bool:
    if args.no_judge:
        return False
    if args.judge:
        return True
    return os.getenv("JUDGE_AUTO_EVAL", "").strip().lower() in {"1", "true", "yes", "on"}


def _run_judge_for_paths(paths: dict[str, str], topic: str) -> bool:
    from pathlib import Path

    from src.harness.judge_eval import JudgeError, evaluate_and_write_survey_artifacts

    run_dir = Path(paths.get("markdown") or paths.get("html") or ".").parent
    try:
        result = evaluate_and_write_survey_artifacts(run_dir=run_dir, topic=topic)
    except JudgeError as exc:
        print(f"Judge evaluation failed: {exc}", file=sys.stderr)
        return False
    print(f"Judge report: {run_dir / 'judge_report.md'}")
    print(json.dumps(result.get("judge", {}), indent=2, ensure_ascii=False))
    return True


if __name__ == "__main__":
    sys.exit(main())
