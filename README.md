# Survey Harness

Agentic harness for academic survey workflows. The current codebase keeps the
original plan-stage pipeline and adds an Intern-S2 backend adapter, a small
tool-calling agent loop, and MinerU/Sciverse skill adapters.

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

Edit `.env` and fill in:

- `INTERN_S2_API_KEY` or the backward-compatible `INTERN_API_KEY`
- `MINERU_API_KEY` for MinerU precise API. The default lightweight Agent API can run without a token.
- `SCIVERSE_API_TOKEN`
- `OPENAI_IMAGE_API_KEY` for the OpenAI-compatible image provider

Do not commit `.env`. It is ignored by `.gitignore`.

Official Intern-S2 defaults:

```dotenv
INTERN_S2_API_BASE_URL=https://chat.intern-ai.org.cn/api/v1
INTERN_S2_MODEL=intern-s2-preview
INTERN_S2_THINKING_MODE=true
```

## Run Mock Tests

```bash
python run_pipeline.py --topic "World Models" --stage plan --mock
python run_pipeline.py --topic "Large Language Model Unlearning" --stage plan --mock
```

## Run Existing Plan Pipeline

```bash
# Uses MockLLM automatically if no Intern key is configured.
python run_pipeline.py --topic "World Models" --stage plan
```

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
- arXiv: `arxiv_search_papers`, `arxiv_get_paper`, `arxiv_download_pdf`
- Survey review helpers: `survey_plan_queries`, `survey_compact_evidence`
- Research images: `generate_research_figure`

Build the default tool manager with:

```python
from src.harness.skills.registry import build_default_skill_manager

manager = build_default_skill_manager()
```

For literature survey recall, use Sciverse tools flexibly instead of relying on
one narrow query:

- Use `survey_plan_queries` to turn a topic into compact search queries before
  calling Sciverse.
- Use `sciverse_search_papers` for metadata-first candidate discovery across
  titles, abstracts, years, venues, authors, keywords, DOI, publication types,
  and advanced filters from `sciverse_list_catalog`.
- Use `sciverse_semantic_search` for passage-level evidence. Prefer several
  expanded queries with synonyms, methods, applications, and review/survey
  phrasing; use `top_k` around 20-50 for broad recall and deduplicate by
  `doc_id`.
- Use `sciverse_read_content` after search hits to expand promising `doc_id`
  and `offset` pairs into surrounding Markdown context.
- Use `sciverse_get_resource` only when Markdown content references an explicit
  figure or table resource file.
- Use `survey_compact_evidence` after retrieval to deduplicate records and keep
  source references token-efficient for synthesis.

Use arXiv as a lightweight supplement for recent preprints and fresh leads that
Sciverse may not cover yet. `arxiv_search_papers` returns metadata, abstracts,
and PDF URLs. `arxiv_download_pdf` saves a local PDF artifact and returns a
`mineru_parse_file` hint so MinerU can parse full text when needed. arXiv does
not require an API key; keep `ARXIV_REQUEST_DELAY_SECONDS=3` for polite access.

## Research Figure Generation

`generate_research_figure` uses an OpenAI-compatible Responses API endpoint
with the `image_generation` tool and `gpt-image-2` as the image model.

Default configuration:

```dotenv
OPENAI_IMAGE_API_BASE_URL=https://agiapi.cloud
OPENAI_IMAGE_RESPONSE_MODEL=gpt-5.5
OPENAI_IMAGE_MODEL=gpt-image-2
IMAGE_ARTIFACT_DIR=.harness/artifacts/images
```

The tool accepts:

- `prompt`: required scientific figure description
- `figure_type`: optional survey figure pattern, such as `taxonomy`, `prisma_flow`, `timeline`, `framework`, `pipeline`, `comparison_matrix`, `landscape_map`, or `evidence_gap_map`
- `survey_topic`: optional literature review topic
- `paper_context`: optional section or argument context from the survey
- `key_findings`: optional findings, claims, trends, or gaps to visualize
- `taxonomy_nodes`: optional categories, stages, methods, or dimensions to arrange
- `caption`: optional intended figure caption
- `constraints`: optional scientific accuracy or layout constraints
- `filename`: optional output filename
- `size`: `1024x1024`, `1024x1536`, or `1536x1024`
- `style`: optional visual style such as `Nature-style schematic`
- `labels`: optional exact labels to include

Outputs are saved as local image artifacts and returned as `artifact_path`.

## Verification

Run unit and mocked integration tests:

```bash
python -m pytest tests -q
```

Expected current result:

```text
14 passed
```

Live smoke checks verified during development:

- Intern-S2 minimal chat
- Intern-S2 + `AgentLoop` dummy tool call
- Intern-S2 + Sciverse `sciverse_semantic_search`
- Intern-S2 + MinerU `mineru_parse_url`

## Outputs

- `outputs/plan.json`
- `logs/run.log`

`outputs/` and `logs/` are runtime artifacts and should not be committed for new changes.
