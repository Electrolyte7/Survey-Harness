from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.harness.judge_eval import (
    OpenAICompatibleJudgeClient,
    evaluate_survey_artifacts,
    render_judge_markdown,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run LLM-as-judge survey evaluation.")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible API base URL.")
    parser.add_argument("--api-key", default=None, help="API key. Defaults to .env values.")
    parser.add_argument("--model", default=None, help="Judge model. Defaults to JUDGE_MODEL or gpt-5.5.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("models", help="List available judge backend models.")

    run = sub.add_parser("run", help="Evaluate one survey run directory.")
    run.add_argument("--run-dir", required=True, type=Path)
    run.add_argument("--topic", required=True)
    run.add_argument("--output", type=Path, default=None)
    run.add_argument("--markdown-output", type=Path, default=None)

    args = parser.parse_args()
    client = OpenAICompatibleJudgeClient(
        api_base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
    )

    if args.command == "models":
        for model in client.list_models():
            print(model)
        return 0

    result = evaluate_survey_artifacts(run_dir=args.run_dir, topic=args.topic, client=client)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        markdown_path = args.markdown_output or args.output.with_suffix(".md")
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_path.write_text(render_judge_markdown(result), encoding="utf-8")
    elif args.markdown_output:
        args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_output.write_text(render_judge_markdown(result), encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
