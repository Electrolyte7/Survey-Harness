# LLM-as-Judge Evaluation Experiment

## Scope

This branch adds a lightweight survey-quality judge adapter for OpenAI-compatible APIs. It is designed for the hackathon survey harness, where review quality depends on evidence grounding, citation support, coverage, synthesis, literature matrix quality, and repair actions.

External reference projects were cloned outside the repo at `D:\hack_codex\reference\llm-judge-projects`:

- `deepeval`: G-Eval style rubric-based LLM evaluation.
- `prometheus-eval`: absolute/relative rubric judge interface with 1-5 scoring.
- `ALCE`: citation precision/recall and attribution-oriented evaluation.
- `Awesome-LLM-as-a-judge`: survey index for judge reliability and bias risks.

The repo does not vendor these projects. It absorbs the useful pattern: deterministic artifact loading first, then a small rubric judge call.

## Backend

The judge client reads `.env` in this order:

- `JUDGE_API_BASE_URL`, otherwise `OPENAI_IMAGE_API_BASE_URL`
- `JUDGE_API_KEY`, otherwise `OPENAI_IMAGE_API_KEY`
- `JUDGE_MODEL`, otherwise `gpt-5.5`

The current AGI API endpoint responded at:

```text
https://agiapi.cloud/v1/models
```

Available models included:

```text
gpt-5.5
gpt-5.4
gpt-5.4-mini
gpt-5.2
gpt-5.2-pro
gpt-5.3-codex
gpt-image-2
```

Recommended use:

- `gpt-5.5` for final judge reports.
- `gpt-5.4-mini` only for quick smoke evaluation while tuning prompts.

## CLI

List models:

```powershell
python scripts\judge_eval.py models
```

Evaluate a run directory:

```powershell
python scripts\judge_eval.py --model gpt-5.4-mini run `
  --run-dir D:\hack_codex\eval_runs\evidence_grounded_world_models `
  --topic "World Models" `
  --output D:\hack_codex\eval_runs\evidence_grounded_world_models\judge_gpt54mini.json
```

Run the normal task and automatically write judge reports after artifacts are produced:

```powershell
python run_pipeline.py --topic "World Models" --mock --judge
```

Or enable automatic post-task evaluation by environment:

```powershell
$env:JUDGE_AUTO_EVAL='1'
python run_pipeline.py --topic "World Models"
```

Reports are written into the active output directory:

- `judge_report.json`
- `judge_report.md`

## Branch Smoke Results

```text
judge_eval: 62 passed
new_skills: 58 passed
feature/evidence-grounded-survey: 91 passed
```

## End-to-End Judge Smoke

Generated an offline `feature/evidence-grounded-survey` run with a deliberately injected false claim:

```powershell
$env:OUTPUT_DIR='D:\hack_codex\eval_runs\evidence_grounded_world_models'
python run_pipeline.py --topic "World Models" --stage all --offline --inject-false-claim
```

Then judged it with `gpt-5.4-mini`. The judge returned:

- `overall_score`: 3
- Detected the unsupported injected demo claim.
- Flagged weak cross-paper synthesis.
- Flagged the literature table for missing `source_ref` / `evidence_ids`.
- Suggested concrete repair actions.

This is a useful signal for our harness because it checks the same things we care about: evidence chain quality, citation support, synthesis, and table quality.

## Current Design Choice

Generation remains on Intern-S2. Evaluation uses a separate OpenAI-compatible judge model, defaulting to `gpt-5.5`, to reduce self-evaluation bias.

The implementation absorbs:

- ALCE/AIS: deterministic citation id and source-link precheck before LLM judging.
- G-Eval: rubric-based evaluation over custom dimensions.
- Prometheus: explicit 1-5 score scale plus feedback and repair actions.

The judge is not a skill. It is a post-task evaluator that runs after artifacts are written.
