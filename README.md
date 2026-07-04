# Survey Harness

## Setup

```bash
conda create -n survey-harness python=3.11 -y
conda activate survey-harness
```

## Install

```bash
pip install -r requirements.txt
```

## Configure API

```bash
cp .env.example .env
```

Edit `.env` and fill in `INTERN_API_KEY`.

## Run Mock Tests

```bash
python run_pipeline.py --topic "World Models" --stage plan --mock
python run_pipeline.py --topic "Large Language Model Unlearning" --stage plan --mock
```

## Run Intern-S2 API Test

```bash
python run_pipeline.py --topic "World Models" --stage plan
```

## Outputs

- `outputs/plan.json`
- `logs/run.log`
