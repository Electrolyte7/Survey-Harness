# Survey Harness

An **evidence-grounded survey harness**: given a topic, it discovers papers,
builds an evidence bank with hard provenance, writes a survey where *every
factual sentence is bound to a citation*, verifies each claim, and renders a
self-contained interactive HTML report. The differentiator is anti-hallucination
— not "an LLM that writes a survey", but a pipeline where each claim traces to a
verbatim evidence snippet and unsupported/overclaimed sentences are caught and
shown.

Data comes from Sciverse (discovery + evidence chunks with provenance) and arXiv
(recent preprints), ranked by a quality + recency filter, with the Intern-S2
LLM doing understanding/writing; it runs fully offline on a bundled fixture when
no keys are set.

## Quick start (no keys needed)

```bash
pip install -r requirements.txt
python run_pipeline.py --topic "World Models" --stage all --offline --inject-false-claim
open outputs/report.html   # or xdg-open on Linux
```

`--offline` uses bundled fixture papers + a deterministic MockLLM.
`--inject-false-claim` plants a deliberately unsupported sentence so you can see
the citation verifier catch it in the report's Verification panel.

## Interactive web UI

```bash
python webapp.py            # serves http://127.0.0.1:8000/ and opens the browser
```

A single-page UI (stdlib HTTP, no extra deps) to enter a **topic**, pick the
**source** (Sciverse / arXiv / both) and **model** (default Intern-S2 Preview),
and watch the run progress stage-by-stage (a live timeline with per-stage
detail + elapsed time) before the finished report is embedded inline. Tick
**Offline demo** for an instant, no-keys run on the bundled papers. Styling is
unified with the report (the "Academic" theme). Each run writes to its own
`outputs/web/<run_id>/`.

## Evidence-grounded survey pipeline

Seven stages; each reads the previous stage's JSON from `outputs/` and writes its
own, so any stage runs standalone (`--stage <name>`) or chained (`--stage all`):

| Stage | Output | What it does |
| --- | --- | --- |
| `plan` | `plan.json` | Search queries + outline + writing constraints |
| `discover` | `discovery.json` | Retrieve (Sciverse + arXiv) → dedup → relevance filter → citation enrichment → quality+recency rank → `PaperRef[]` |
| `cards` | `evidence.jsonl` + `cards.json` | Deterministic evidence bank (verbatim snippets + provenance), then grounded `PaperCard`s |
| `taxonomy` | `taxonomy.json` | Multi-label taxonomy + timeline over the cards |
| `write` | `draft.json` | Per-section, sentence-level claims each carrying `citations` (no citation, no factual claim) |
| `verify` | `verified.json` | Per-claim verdict: supported / partially / unsupported / overclaim / uncited |
| `render` | `report.html` + `report.md` | Self-contained report: timeline, taxonomy, paper cards, body with clickable citations → evidence drawer, verification panel |

### Anti-hallucination mechanisms

1. **Evidence bank** — every row is a verbatim snippet with provenance (`paper_id`, `doc_id`, `chunk_id`, `section`, `page`/`offset`, `score`), persisted to `evidence.jsonl`.
2. **Grounded generation** — every LLM stage sees only retrieved evidence and is told to write "insufficient evidence" rather than invent.
3. **Claim–citation binding** — the writer emits sentence-level claims, each with `citations` into the bank.
4. **Referential integrity** (deterministic) — a factual sentence must cite, and every cited id must resolve to real evidence, else it is flagged.
5. **Numeric guard** (deterministic) — any number/superlative in a sentence must trace to the cited evidence, else it is an overclaim.
6. **Citation verifier** (LLM, with a lexical fallback) — classifies each claim against its cited evidence.

Discovery and evidence retrieval are **deterministic** (the LLM never decides
which papers are "important"), which is what gives citations reproducible
provenance.

### Paper sources & quality/recency ranking

`discover` pulls from two sources, selectable with `--source {sciverse,arxiv,both}`
(default `both`):
- **Sciverse** — indexed metadata + full-text evidence chunks (`doc_id` → semantic search).
- **arXiv** — recent preprints via the public Atom API (no key); evidence is the
  abstract, or (opt-in `--arxiv-fulltext`) the PDF parsed by MinerU into
  full-text chunks with char-offset provenance.
A paper found in both is deduped by title, keeping the evidence-rich Sciverse copy.

Candidates are then ranked to **balance quality and recency** (兼具质量与时效性):
- **Quality** — real citation counts from a single Semantic Scholar batch lookup
  (by arXiv-id/DOI) → citation *velocity* (cites/year); falls back to
  venue/peer-review/centrality proxies when S2 is unreachable or unmatched.
  Set `SEMANTIC_SCHOLAR_API_KEY` for reliable, higher rate limits (unauthenticated
  S2 often 429s — the pipeline retries then fails open).
- **Recency** — time-decayed score from the publication year/date.
- **Two-track selection** reserves slots for the top papers by quality *and* by
  recency (interleaved), then fills the rest by a blended score, so the survey
  covers both seminal high-impact work and the latest preprints. Tunable via the
  `RANK_*` env vars.

### Context compaction (long-horizon scaling)

Every LLM prompt is assembled against a **token budget**, so the pipeline scales
to hundreds of papers without overflowing the model window — while staying a
transparent no-op at today's scale. It is **budget-driven and dormant until
needed**: below budget the full content passes and behavior is unchanged; above
budget each stage ranks-then-trims and falls back to map-reduce, so a prompt can
never exceed the budget. Dependency-light — a char-based token proxy
(`len // 4`) and local lexical relevance, no tokenizer/embeddings/API.

- **Writer** — each section gets its *own* most-relevant evidence (lexically
  ranked against the section title, capped at `WRITER_EVIDENCE_TOP_K` and the
  budget), instead of the same first-N rows for every section.
- **Taxonomy** — one call when the cards fit; above budget it batches the cards,
  builds a partial taxonomy per batch, then merges the partials into one.
- **Relevance** — one call when candidates fit; above budget it reranks by topic
  relevance, batches, and unions the kept ids (a whole-survey never-nuke guard
  keeps all if the filter drops everything).
- **Universal render guard** — evidence/paper blocks trim rows to fit the budget
  as a final safety net.
- **Rolling synthesis** (`WRITER_ROLLING_SYNTHESIS=true`, opt-in) — writes
  sections sequentially, each seeing a compact summary of prior sections for
  cross-section continuity.

Tunable via `COMPACTION_ENABLED`, `LLM_PROMPT_BUDGET_TOKENS`,
`WRITER_EVIDENCE_TOP_K`, `WRITER_ROLLING_SYNTHESIS`. When compaction activates
it logs (e.g. `taxonomy: N cards exceed budget -> K batches + merge`), so the
behavior is observable.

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
- `OPENAI_IMAGE_API_KEY` when `ENABLE_OVERVIEW_IMAGE=true` and you want the report to include an automatically generated overview figure

For hackathon debugging this branch keeps `.env` available locally; avoid sharing production keys outside the team.

Official Intern-S2 defaults:

```dotenv
INTERN_S2_API_BASE_URL=https://chat.intern-ai.org.cn/api/v1
INTERN_S2_MODEL=intern-s2-preview
INTERN_S2_THINKING_MODE=false
```

For faster live runs, configure multiple Intern-S2 keys:

```dotenv
INTERN_S2_API_KEYS=key_two,key_three,key_four
INTERN_S2_MAX_CONCURRENCY=3
```

When multiple keys are present, the harness round-robins requests through
`InternS2ClientPool` and defaults concurrency to the number of configured keys.
Set `INTERN_S2_MAX_CONCURRENCY=1` to force sequential execution.

## Overview Figure Generation

`ENABLE_OVERVIEW_IMAGE=true` runs a non-blocking overview figure step before
rendering. It reuses the `generate_research_figure` skill adapter, writes
`overview_image.json` plus `overview/overview.png`, and embeds the image directly
into `report.html` so the web preview can display it without a separate static
asset route. If the image API fails, the report still renders and the failure is
recorded in `overview_image.json`.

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
170 passed
```

Tests use dependency injection (fake LLM / fake HTTP session) and never hit the
network. The live Sciverse/Intern-S2 path is exercised via `FakeSession` tests
that assert the exact endpoints, payloads, and response→schema mapping.

## Outputs

The full pipeline writes to `outputs/`:

- `plan.json`, `discovery.json`, `evidence.jsonl`, `cards.json`, `taxonomy.json`, `draft.json`, `verified.json`
- `report.html` (self-contained, open in a browser) and `report.md`
- `overview_image.json` and `overview/overview.png` when overview image generation is enabled
- `logs/run.log`

`outputs/` and `logs/` are runtime artifacts and should not be committed.
