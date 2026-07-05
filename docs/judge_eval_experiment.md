# LLM-as-Judge Evaluation Experiment

This branch adds a lightweight post-run judge for evidence-grounded survey outputs. The judge is not a skill: it runs after report artifacts are written and produces `judge_report.json` plus `judge_report.md`.

## Backend

The judge client reads:

- `JUDGE_API_BASE_URL`, otherwise `OPENAI_IMAGE_API_BASE_URL`, otherwise `OPENAI_API_BASE_URL`
- `JUDGE_API_KEY`, otherwise `OPENAI_IMAGE_API_KEY`, otherwise `OPENAI_API_KEY`
- `JUDGE_MODEL`, otherwise `gpt-5.5`

Recommended use:

- `gpt-5.5` for final reports.
- Smaller judge models only for smoke tuning.

## CLI

List models:

```powershell
python scripts\judge_eval.py models
```

Evaluate a run directory:

```powershell
python scripts\judge_eval.py --model gpt-5.5 run `
  --run-dir D:\hack_codex\eval_runs\evidence_grounded_world_models `
  --topic "World Models"
```

Run the normal task and automatically write judge reports:

```powershell
python run_pipeline.py --topic "World Models" --stage all --offline --judge
```

Or enable automatic post-task evaluation:

```powershell
$env:JUDGE_AUTO_EVAL='1'
python run_pipeline.py --topic "World Models" --stage all
```

Disable environment-driven judge:

```powershell
python run_pipeline.py --topic "World Models" --stage all --no-judge
```

## Design

The evaluator combines three practical ideas from LLM-as-judge and citation-grounding work:

- deterministic artifact loading and citation precheck before LLM judging
- rubric-based 1-5 scoring
- concrete findings and repair actions for re-retrieval, evidence repair, citation repair, matrix repair, or rewriting

Current artifact inputs:

- `plan.json`
- `report.md`
- `evidence.jsonl`
- `literature_matrix.json` when available
- citation audit JSON when available
