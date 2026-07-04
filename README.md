# Survey Harness

Agentic harness for academic survey workflows. The pipeline now supports a
complete mockable path from a topic to a polished Markdown survey:

```text
topic
  ↓
plan.json
  ↓
papers.json / evidence.json
  ↓
synthesis.json
  ↓
figures.json / figures/
  ↓
survey_draft.md
  ↓
verification_report.json / survey_verified.md
  ↓
final_survey.md
```

## Setup

```bash
conda create -n survey-harness python=3.11 -y
conda activate survey-harness
```

## Install

```bash
pip install -r requirements.txt
```

For development and tests:

```bash
pip install -r requirements-dev.txt
```

## Configure API

```bash
cp .env.example .env
```

Edit `.env` and fill in:

- `INTERN_S2_API_KEY` or the backward-compatible `INTERN_API_KEY`
- `MINERU_API_KEY` for MinerU precise API. The default lightweight Agent API can run without a token.
- `SCIVERSE_API_TOKEN`

Do not commit `.env`. It is ignored by `.gitignore`.

Real API keys are optional. The mock demo path does not depend on Intern-S2,
Sciverse, or MinerU credentials.

Official Intern-S2 defaults:

```dotenv
INTERN_S2_API_BASE_URL=https://chat.intern-ai.org.cn/api/v1
INTERN_S2_MODEL=intern-s2-preview
INTERN_S2_THINKING_MODE=true
```

## Supported Stages

- `plan`: produce `outputs/plan.json`
- `read`: retrieve or mock papers and evidence
- `synthesize`: build a taxonomy, method comparison, and challenges
- `figures`: extract or mock paper figures and select relevant images
- `write`: generate a Markdown survey draft
- `verify`: check citations, evidence ids, and weak support
- `polish`: produce final Markdown with tables and selected figures
- `all`: run `plan → read → synthesize → figures → write → verify → polish`

## Run Mock Pipeline

```bash
python run_pipeline.py --topic "World Models" --stage plan --mock
python run_pipeline.py --topic "World Models" --stage read --mock
python run_pipeline.py --topic "World Models" --stage synthesize --mock
python run_pipeline.py --topic "World Models" --stage figures --mock
python run_pipeline.py --topic "World Models" --stage write --mock
python run_pipeline.py --topic "World Models" --stage verify --mock
python run_pipeline.py --topic "World Models" --stage polish --mock
python run_pipeline.py --topic "World Models" --stage all --mock
```

## Run Web UI

Install the base dependencies:

```bash
pip install -r requirements.txt
```

Start the web app:

```bash
uvicorn web_app:app --reload
```

Open:

```text
http://127.0.0.1:8000
```

By default the UI runs the configured live APIs. Enable `Use mock data` in the
UI only when you want a deterministic local demo.

Backend PDF generation is optional. The Web UI starts without WeasyPrint, and
the PDF button falls back to browser print/save-as-PDF when the backend PDF
endpoint is unavailable. To enable backend PDF downloads:

```bash
pip install -r requirements-pdf.txt
```

Markdown downloads contain `final_survey.md` only. If the survey includes
figures, the Markdown image paths expect a sibling `figures/` directory from the
same output folder. The Web UI serves those images directly; a bundled zip
download can be added later.

## Run Plan Pipeline With Optional Live Backend

```bash
# Uses MockLLM automatically if no Intern key is configured.
python run_pipeline.py --topic "World Models" --stage plan
```

You can also run the live-enhanced full pipeline when API keys are configured:

```bash
python run_pipeline.py --topic "reasoning" --stage all
```

## Quality Upgrades

The full pipeline keeps the deterministic mock path stable while adding
best-effort live quality improvements:

- Stage 2 `read` has broader Sciverse metadata extraction for authors, years,
  venues, abstracts, URLs, and DOIs. It keeps raw Sciverse items in metadata for
  debugging, recursively searches nested metadata, cleans encoded author lists,
  and deduplicates papers by DOI, normalized title, and URL.
- Stage 3 `synthesize` can call Intern-S2 in non-mock runs to build a stronger
  taxonomy, method comparison, open challenges, and section plan from packed
  evidence. JSON output is extracted from `BEGIN_JSON` / `END_JSON`, fenced
  JSON, or prose-wrapped objects, and one repair call is attempted before
  deterministic fallback.
- Stage 4 `figures` writes `outputs/figures.json` and `outputs/figures/`.
  Mock mode generates clearly labeled demo SVG figures. Live mode looks for
  PDFs, local PDF paths, MinerU task ids, or stored MinerU results in paper
  metadata, then reuses the MinerU adapter to extract image candidates. When
  live papers come from Sciverse with only `doc_id` metadata, the stage also
  reads Sciverse Markdown, extracts image references, and downloads image bytes
  through `get_resource`. If MinerU, PDFs, Sciverse resources, or images are
  unavailable, the stage logs a warning and the text survey continues without
  inserted figures.
- Stage 5 `write` can call Intern-S2 in non-mock runs to draft more natural
  Markdown from the synthesis, reference map, and evidence snippets. References
  are always generated from `papers.json`; missing or model-generated References
  are replaced by the program, and model thinking notes or drafts without valid
  evidence markers are rejected before verification.
- Stage 6 `verify` can call Intern-S2 in non-mock runs for evidence-aware
  claim support checks: `supported`, `weakly_supported`, or `unsupported`.
  Batch verification falls back to per-claim verification before using the rule
  checker for any remaining failed claims.
- Stage 7 `polish` inserts only selected figures with readable captions and
  source paper labels. Missing or malformed `figures.json` never blocks final
  Markdown generation.
- Mock mode never depends on real API keys:

```bash
python run_pipeline.py --topic "World Models" --stage all --mock
```

If Intern-S2 or Sciverse is unavailable, the pipeline logs a warning and falls
back to the deterministic local path instead of crashing.

## Intern-S2 Backend

`src/harness/llm/intern_s2.py` exposes:

- `chat(prompt: str) -> str` for compatibility with `PlannerAgent`
- `complete(messages, tools=None, ...) -> LLMResponse` for multi-round chat and tool calls

The adapter supports:

- official `/api/v1/chat/completions` endpoint normalization
- `thinking_mode`
- OpenAI-compatible `tools`
- tool call parsing
- structured exceptions for config, request, auth, rate limit, timeout, API, and malformed response errors

## Agent Loop And Skills

`src/harness/agent_loop.py` provides a minimal loop:

1. Send messages plus active tool schemas to Intern-S2.
2. Execute returned `tool_calls` through `SkillManager`.
3. Append `role: "tool"` results with matching `tool_call_id`.
4. Continue until the model returns a final answer.

Current skill adapters:

- MinerU: `mineru_parse_url`, `mineru_parse_file`, `mineru_get_result`
- Sciverse: `sciverse_list_catalog`, `sciverse_search_papers`, `sciverse_semantic_search`, `sciverse_read_content`, `sciverse_get_resource`

Build the default tool manager with:

```python
from src.harness.skills.registry import build_default_skill_manager

manager = build_default_skill_manager()
```

## Verification

Run unit and mocked integration tests:

```bash
python -m pytest tests -q
```

Live smoke checks verified during development:

- Intern-S2 minimal chat
- Intern-S2 + `AgentLoop` dummy tool call
- Intern-S2 + Sciverse `sciverse_semantic_search`
- Intern-S2 + MinerU `mineru_parse_url`

## Outputs

- `outputs/plan.json`
- `outputs/papers.json`
- `outputs/evidence.json`
- `outputs/synthesis.json`
- `outputs/figures.json`
- `outputs/figures/`
- `outputs/survey_draft.md`
- `outputs/survey_draft.json`
- `outputs/verification_report.json`
- `outputs/survey_verified.md`
- `outputs/final_survey.md`
- `outputs/final_survey.json`
- `logs/run.log`

`outputs/` and `logs/` are runtime artifacts and should not be committed for new changes.
