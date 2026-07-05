from __future__ import annotations

import argparse
import json
import os
import sys

STAGES = [
    "plan",
    "discover",
    "cards",
    "taxonomy",
    "figures",
    "write",
    "verify",
    "citation-audit",
    "overview",
    "render",
    "judge",
    "all",
]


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
    judge_group = parser.add_mutually_exclusive_group()
    judge_group.add_argument("--judge", action="store_true", default=None, help="Run LLM-as-judge after render.")
    judge_group.add_argument("--no-judge", action="store_false", dest="judge", help="Disable judge even when JUDGE_AUTO_EVAL=1.")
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
        if _judge_enabled(args.judge):
            paths.update(pipeline.run_judge(topic))
        print(json.dumps(paths, indent=2, ensure_ascii=False))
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
    elif args.stage == "figures":
        _dump(pipeline.run_figures(topic))
    elif args.stage == "write":
        _dump(pipeline.run_write(topic, inject_false_claim=args.inject_false_claim))
    elif args.stage == "verify":
        verified = pipeline.run_verify(topic)
        print(json.dumps(verified.summary, indent=2, ensure_ascii=False))
    elif args.stage == "citation-audit":
        print(json.dumps(pipeline.run_citation_audit(topic), indent=2, ensure_ascii=False))
    elif args.stage == "overview":
        _dump(pipeline.run_overview(topic))
    elif args.stage == "render":
        paths = pipeline.run_render(topic)
        print(json.dumps(paths, indent=2, ensure_ascii=False))
    elif args.stage == "judge":
        paths = pipeline.run_judge(topic)
        print(json.dumps(paths, indent=2, ensure_ascii=False))
    return 0


def _dump(model) -> None:
    print(json.dumps(model.model_dump(), indent=2, ensure_ascii=False))


def _judge_enabled(cli_value: bool | None) -> bool:
    if cli_value is not None:
        return bool(cli_value)
    value = os.getenv("JUDGE_AUTO_EVAL")
    return bool(value and value.strip().lower() in {"1", "true", "yes", "on"})


if __name__ == "__main__":
    sys.exit(main())
