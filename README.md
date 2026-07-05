# Survey Harness

Agentic harness for academic survey workflows. The current codebase runs a lightweight local survey pipeline with structured retrieval, evidence cards, section drafts, citation auditing, and optional research-figure generation.

## Setup

```bash
conda create -n survey-harness python=3.11 -y
conda activate survey-harness
```

## Install

```bash
pip install -e .
# or, if you prefer pinned requirements:
# pip install -r requirements.txt
```

## Configure API

```bash
cp .env.example .env
```

Edit `.env` and fill in the services you want to use:

- `INTERN_S2_API_KEY` or the backward-compatible `INTERN_API_KEY`
- `SCIVERSE_API_TOKEN`
- `SCIVERSE_TIMEOUT_SECONDS` if you want to tune live retrieval latency
- `MINERU_API_KEY` if you want MinerU enrichment
- arXiv does not require a key; tune `ARXIV_REQUEST_DELAY_SECONDS` only if needed
- `OPENAI_IMAGE_API_KEY` if you want optional research-figure generation with `gpt-image-2`
- `ENABLE_MEMORY=true` plus `MEMORY_DIR` / `MEMORY_TOP_K` if you want local semantic memory across runs
- `ENABLE_REVIEW_LOOP=true` plus `SURVEY_REFINE_ROUNDS` if you want the bounded writer/critic/verifier refinement loop

Do not commit `.env`. It is ignored by `.gitignore`.

Official Intern-S2 defaults:

```dotenv
INTERN_S2_API_BASE_URL=https://chat.intern-ai.org.cn/api/v1
INTERN_S2_MODEL=intern-s2-preview
INTERN_S2_THINKING_MODE=true
```

The image skill uses an OpenAI-compatible Responses API endpoint. In this repo the default gateway/base URL is the proxy-friendly `https://agiapi.cloud`, and you can override it with `OPENAI_IMAGE_API_BASE_URL` if needed.

## Run the harness

Mocked survey run with memory and review enabled:

```bash
python run_pipeline.py --topic "World Models" --stage survey --mock --memory --review
```

Optional figure generation:

```bash
python run_pipeline.py --topic "World Models" --stage survey --mock --figure
```

Local server + browser UI:

```bash
survey-harness-server --port 8000
```

Then open http://127.0.0.1:8000 in a browser.

Real API smoke mode:

```bash
python run_pipeline.py --topic "World Models" --stage survey --require-real-api
```

Plan-only run:

```bash
python run_pipeline.py --topic "World Models" --stage plan --mock
```

## Output format

The survey markdown is rendered in a literature-review style structure:

- Abstract
- Keywords
- 1. Introduction
- 2. Survey Methodology
- 3. Taxonomy of Approaches
- 4. Comparative Analysis
- 5. Challenges and Future Directions
- 6. Conclusion
- References
- Evidence appendix
- Audit summary

The draft is still evidence-backed: each section paragraph carries explicit evidence IDs, and the run keeps intermediate JSON artifacts on disk for inspection.

## Skills and tools

`src/harness/skills/manager.py` provides stage-aware tool registration and a skill manifest. The default bundle includes:

- Sciverse retrieval tools
- arXiv retrieval tools for recent preprints and PDF download
- MinerU parsing tools
- lightweight survey review helpers for query planning, evidence compaction, citation registry, extraction, screening, and gap synthesis
- `generate_research_figure` for optional publication-style figures

Use Sciverse for structured literature retrieval, then supplement with arXiv when fresh preprints or PDF-level evidence are needed. `arxiv_download_pdf` writes a local PDF artifact and returns a `mineru_parse_file` hint so MinerU can parse full text.

Survey helper tools are deliberately small and stage-tagged, so the agent can load only the planning, retrieval, extraction, screening, synthesis, or export tools relevant to the current step.

The figure skill is opt-in via `ENABLE_RESEARCH_FIGURES=false` or the CLI `--figure` flag.

## Mock fallback vs live smoke

Normal local runs remain mock-friendly. If the harness cannot reach a live service, it may fall back to mock behavior by default.

For real API smoke runs, pass `--require-real-api` or set `ALLOW_MOCK_FALLBACK=false`. That disables mock fallback, so the run will fail fast if Intern-S2 or Sciverse is missing instead of silently switching to mock output.

## Verification

Run unit and mocked integration tests:

```bash
python -m pytest tests -q
```

## Outputs

A survey run writes a dedicated run directory under `outputs/` containing:

- `references.json`
- `references.bib`
- `references.csl.json`
- `citation-map.json`
- `citation-resolver.json`
- `memory_context.json`
- `memory_snapshot.json`
- `memory_summary.json`
- `plan_memory_context.json`
- `review_transcript.json`
- optional `figures/` assets when `--figure` is enabled

`outputs/` and `logs/` are runtime artifacts and should not be committed for new changes.
