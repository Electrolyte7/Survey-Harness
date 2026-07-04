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
