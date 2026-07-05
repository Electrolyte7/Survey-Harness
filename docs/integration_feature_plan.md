# Evidence-Grounded Integration Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Merge the best local/remote branch modules into the latest `feature/evidence-grounded-survey` without replacing its current evidence-grounded pipeline.

**Architecture:** Keep `feature/evidence-grounded-survey` as the base pipeline (`plan -> discover -> cards -> taxonomy -> write -> verify -> render`) and integrate other branches as bounded modules behind stable interfaces. Do not wholesale merge older pipeline rewrites; port infrastructure, skills, evaluation, citation, memory, and image features with compatibility adapters and tests.

**Tech Stack:** Python 3.10+, pytest, requests, python-dotenv, Intern-S2 chat completions, OpenAI-compatible judge/image APIs, Sciverse, arXiv, MinerU, stdlib web server/current web UI.

---

## Current Execution Checkpoint

This document is now being executed on branch `c5ymerge`, based on the latest checked `origin/feature/evidence-grounded-survey` commit `d43b21d`.

Already completed:

- Created isolated worktree branch `c5ymerge`.
- Reapplied and committed the local baseline work as `6de9972 chore: prepare c5ymerge integration base`.
- Preserved the current evidence-grounded pipeline and its recent context compaction/PDF-print behavior.
- Kept Intern-S2 load balancing, thinking-off defaults, and the enhanced literature matrix skill baseline.
- Ported fable5 modern skill infrastructure in `c4928b8 feat: add stage-aware skill manager`.
- Ported the new_skills research figure tool in `871b8f2 feat: add research figure generation skill`.
- Ported judge_eval as a post-run evaluator in `0623ec0 feat: add post-run judge evaluation`.
- Added deterministic `literature_matrix.json` artifact generation in `9a947b8 feat: write grounded literature matrix artifact`.
- Added partial source failure tolerance in `529b55c fix: tolerate partial source failures`.
- Current verification: `python -m pytest -q` passes with 154 tests.

Immediate merge order:

1. Continue with citation auditability: citation map, bibliography rendering, and deterministic audit artifacts.
2. Add single-run stage memory / artifact trail without long-term cross-run retrieval.
3. Port overview image and paper figure extraction with safe asset routing.
4. Add author cleanup.
5. Optionally port bounded review orchestrator behind a disabled-by-default flag.

Current constraint: do not wholesale merge any alternate pipeline/server from other branches.

---

## Current Base And Branch Inventory

Base target should be updated to latest remote before integration:

- `origin/feature/evidence-grounded-survey@d43b21d`
- New base commits after local HEAD:
  - `a5463ac feat: add budget-driven context compaction for long-horizon surveys`
  - `d43b21d feat: pdf print`

Current local worktree has uncommitted changes that must be protected before integration:

- Intern-S2 thinking off and multi-key load balancing:
  - `.env.example`
  - `README.md`
  - `src/harness/config.py`
  - `tests/test_config.py`
- Literature matrix skill migration/enhancement:
  - `src/harness/skills/registry.py`
  - `src/harness/skills/adapters/survey_review.py`
  - `tests/skills/test_registry.py`
  - `tests/skills/test_survey_review.py`

Candidate branches:

- `fable5`: modern skill infrastructure, citation/bibliography/audit modules, memory/retrieval index, artifacts, bounded review orchestrator. Do not merge its pipeline/server wholesale.
- `new_skills`: latest skills: image generation, survey review helpers, enhanced Sciverse/arXiv tool descriptions.
- `judge_eval`: LLM-as-judge module and tests.
- `feat/overview-image`: overview image generation, figure extraction, safe image asset routing, author cleanup.
- `origin/feature/evidence-grounded-survey`: latest base already includes context compaction and PDF print; preserve these.

---

## Integration Rules

- Do not replace `src/harness/pipeline.py` wholesale from `fable5`, `new_skills`, `judge_eval`, `feat/overview-image`, `feat/web-ui`, `feat/mineru-figures`, or `feat/llm-quality-upgrades`.
- Do not replace current evidence schemas wholesale. Add small compatibility fields/classes only when required by new modules.
- Keep existing CLI flags:
  - `--offline`
  - `--source {sciverse,arxiv,both}`
  - `--lang`
  - `--arxiv-fulltext`
  - `--stage`
- Add flags without breaking old behavior:
  - `--judge`
  - `--no-judge`
  - optional `--figures`
  - optional `--overview`
- Preserve current web UI and stdlib server unless a specific web module is safely ported.
- New integrations must fail soft at pipeline boundaries. Image, figure, judge, and optional memory failures should write warnings/artifacts, not crash successful survey generation.
- Tests must be written before implementation for each module.

---

## File Responsibility Map

### Core Skill Infrastructure

- Modify `src/harness/skills/types.py`
  - Add optional `group`, `version`, `stage_tags`, `enabled` to `ToolSpec`.
  - Defaults must preserve existing ToolSpec call sites.
- Replace/enhance `src/harness/skills/manager.py`
  - Port fable5 bundle/stage/context-budget methods while preserving current `openai_tools()` behavior.
- Create `src/harness/skills/context.py`
  - Port `build_skill_context` and `render_skill_context`.
- Modify `src/harness/schemas.py`
  - Add only `SkillManifestEntry` and `SkillManifest`.
- Modify `src/harness/skills/registry.py`
  - Register migrated skills with group/stage tags.

### Skills

- Create/merge `src/harness/skills/adapters/survey_review.py`
  - Keep current enhanced `survey_build_literature_matrix`.
  - Add full new_skills helpers: query planning, evidence compaction, registry, extraction, screening, gap synthesis.
- Create `src/harness/skills/adapters/image_generation.py`
  - Port new_skills research figure skill.
  - Keep scientific review figure parameters: `figure_type`, `survey_topic`, `evidence_ids`, `caption`, `layout`, `style`, `constraints`.
- Modify `src/harness/skills/adapters/sciverse.py`
  - Absorb enhanced descriptions and usage hints only.
  - Avoid breaking existing Sciverse client behavior used by `sources.py`.
- Modify `src/harness/skills/adapters/arxiv.py`
  - Keep current source-compatible client; absorb richer tool schemas/descriptions.
  - Add timeout/429 safety for skill-level calls if missing.

### Judge Evaluation

- Create `src/harness/judge_eval.py`
  - Port judge client, artifact loader, citation precheck, markdown renderer.
- Create `scripts/judge_eval.py`
  - Port CLI.
- Modify `run_pipeline.py`
  - Add `--judge` and `--no-judge`.
  - Add `_should_run_judge(args)`.
  - Call judge after any successful `--stage all` or render-producing stage.

### Citation, Bibliography, Audit

- Create `src/harness/citations.py`
  - Adapt fable5 citation bundle logic to current `Evidence`, `PaperRef`, `PaperCard`, `SurveyDraft` shapes.
- Create `src/harness/bibliography.py`
  - Render author-year bibliography from current discovery/evidence artifacts.
- Create `src/harness/audit_citations.py`
  - Add deterministic audit over evidence ids, bibliography map, and rendered citations.
- Modify `src/harness/render/markdown.py` and `src/harness/render/html.py`
  - Preserve explicit `evidence_id` mapping.
  - Write `literature_matrix.json` and/or citation map where judge can load it.

### Single-Run Memory And Artifacts

- Create `src/harness/artifacts.py`
  - Port fable5 `RunArtifacts` style if small and useful.
- Create `src/harness/stage_memory.py` or adapt `src/harness/memory.py`
  - Do not enable long-term cross-run retrieval by default.
  - Store one-run artifacts: plan summary, discovery summary, evidence ledger, cards, taxonomy, matrix, verifier summary, judge summary.
- Optional later: port `src/harness/retrieval_index.py` only if local stage memory needs search.

### Review Orchestrator

- Create `src/harness/agent_orchestrator.py`
  - Port fable5 bounded writer/critic/verifier loop.
- Do not wire it into main pipeline by default.
- Add optional config/CLI later: `ENABLE_REVIEW_LOOP`.

### Overview And Paper Figures

- Create `src/harness/llm/gpt_image.py`
  - Port from `feat/overview-image`.
  - Must support `OPENAI_API_KEY`, `OPENAI_IMAGE_MODEL`, `OPENAI_IMAGE_SIZE`, timeout, mock fallback.
- Create `src/harness/agents/overview_image.py`
  - Adapt from old `SynthesisOutput/FinalSurvey` dependencies to current `VerifiedSurvey`, `TaxonomyResult`, `Cards`, and `Evidence`.
  - Save:
    - `overview/overview.png` or `overview/overview.svg`
    - `overview/overview_prompt.json`
- Create `src/harness/agents/figures.py`
  - Adapt from `feat/overview-image`/`feat/mineru-figures`.
  - Use current `PaperRef`, `Discovery`, `Evidence`, `TaxonomyResult`.
  - Extract from MinerU results, paper PDF paths/URLs, and Sciverse `read_content` Markdown images.
  - Select at most 3 representative figures.
- Modify `src/harness/schemas.py`
  - Add `FigureItem` and `FigureCollection` with defaults only.
- Create `src/harness/web/assets.py`
  - Port safe image asset routing.
- Modify `src/harness/render/html.py`
  - Safely render overview and selected figures.
  - Do not allow arbitrary external image paths, path traversal, data URI, or unsafe SVG.

### Author Cleanup

- Create `src/harness/utils/authors.py`
  - Port author normalization/dedup from `feat/overview-image`.
- Modify `src/harness/sources.py`
  - Apply author cleanup to Sciverse/arXiv paper metadata construction.
- Optionally modify renderers to format cleaned authors.

### Composite Source Reliability

- Modify `src/harness/sources.py`
  - In `CompositeSource.search_papers`, catch per-source exceptions.
  - If arXiv times out or returns 429, log warning and continue with Sciverse.
  - If all sources fail, return empty list with warnings through logger rather than crashing.
- Modify `src/harness/skills/adapters/arxiv.py`
  - Return structured retryable errors for timeout/rate-limit in tool calls.

---

## Task Plan

### Task 0: Protect Local Work And Update Base

**Files:**
- No code files should be edited in this task.

- [ ] Check current status.

Run:

```powershell
git -C D:\hack_codex\Survey-Harness-evidence-grounded status --short --branch
```

Expected: local modifications are visible.

- [ ] Save current local work.

Run:

```powershell
git -C D:\hack_codex\Survey-Harness-evidence-grounded stash push -u -m "pre-integration local lb matrix skill work"
```

Expected: stash created.

- [ ] Update the base branch to latest remote.

Run:

```powershell
$env:HTTPS_PROXY='http://127.0.0.1:10808'
$env:HTTP_PROXY='http://127.0.0.1:10808'
git -C D:\hack_codex\Survey-Harness-evidence-grounded fetch origin --prune
git -C D:\hack_codex\Survey-Harness-evidence-grounded checkout feature/evidence-grounded-survey
git -C D:\hack_codex\Survey-Harness-evidence-grounded merge --ff-only origin/feature/evidence-grounded-survey
```

Expected: local branch reaches `d43b21d` or newer.

- [ ] Create integration branch.

Run:

```powershell
git -C D:\hack_codex\Survey-Harness-evidence-grounded checkout -b integration/evidence-skills-judge
```

Expected: new branch based on latest `feature/evidence-grounded-survey`.

- [ ] Reapply local work and resolve conflicts.

Run:

```powershell
git -C D:\hack_codex\Survey-Harness-evidence-grounded stash apply "stash@{0}"
```

Expected: either clean apply or conflicts only in config/README/skills files. Resolve by preserving latest base compaction/PDF-print changes plus local Intern-S2 load balancing and matrix skill changes.

- [ ] Run tests.

Run:

```powershell
cd D:\hack_codex\Survey-Harness-evidence-grounded
python -m pytest -q
```

Expected: all tests pass before further integration.

- [ ] Commit baseline integration prep.

Run:

```powershell
git add .
git commit -m "chore: prepare evidence-grounded integration base"
```

Expected: one commit containing only base protection/known local enhancements.

---

### Task 1: Modernize Skill Manager Without Changing Pipeline

**Files:**
- Modify: `src/harness/skills/types.py`
- Modify: `src/harness/skills/manager.py`
- Create: `src/harness/skills/context.py`
- Modify: `src/harness/schemas.py`
- Modify: `tests/skills/test_registry.py`
- Create: `tests/skills/test_skill_context.py`

- [ ] Write failing tests for ToolSpec metadata and stage filtering.

Create/extend tests with assertions equivalent to:

```python
from src.harness.skills.manager import SkillManager
from src.harness.skills.types import ToolSpec

def test_stage_filtered_openai_tools_preserves_default_all_tools():
    manager = SkillManager()
    manager.register_tool(ToolSpec(
        name="plan_tool",
        description="Plan",
        parameters={"type": "object", "properties": {}},
        handler=lambda args: {"ok": True},
        group="survey_review",
        stage_tags=("plan", "retrieve"),
    ))
    manager.register_tool(ToolSpec(
        name="parse_tool",
        description="Parse",
        parameters={"type": "object", "properties": {}},
        handler=lambda args: {"ok": True},
        group="document_parse",
        stage_tags=("parse",),
    ))

    assert {t["function"]["name"] for t in manager.openai_tools()} == {"plan_tool", "parse_tool"}
    assert {t["function"]["name"] for t in manager.openai_tools(stage="plan")} == {"plan_tool"}
    assert {t["function"]["name"] for t in manager.openai_tools(stage="parse")} == {"parse_tool"}
```

- [ ] Run the failing test.

Run:

```powershell
python -m pytest tests\skills\test_registry.py::test_stage_filtered_openai_tools_preserves_default_all_tools -q
```

Expected: fail because current manager lacks stage-aware API.

- [ ] Port `ToolSpec` fields from fable5.

Implementation shape:

```python
@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler
    group: str = "core"
    version: str = "0.1.0"
    stage_tags: tuple[str, ...] = ("survey",)
    enabled: bool = True
```

- [ ] Port fable5 `SkillManager` methods while keeping current behavior.

Required methods:

```python
register_tool(tool, replace=False)
registered_tools()
bundle_catalog(stage=None)
rank_bundles(stage=None, task_text="", context_chars=0)
budgeted_bundle_names(stage=None, task_text="", context_chars=0, max_bundles=4)
openai_tools(stage=None, bundle_names=None)
execute(name, arguments, stage=None)
manifest(run_id, active_stage)
stage_bundles()
```

Compatibility requirement: `manager.openai_tools()` still returns all enabled tools.

- [ ] Add `SkillManifestEntry` and `SkillManifest` to current `schemas.py`.

Use only these classes from fable5; do not port fable5's full schema set.

- [ ] Add `skills/context.py`.

Functions:

```python
build_skill_context(manager, stage, task_text="", context_chars=0, max_bundles=4)
render_skill_context(manager, stage)
```

- [ ] Update all registered tools to include stage tags and groups.

Recommended groups:

- `document_parse`: MinerU tools, stages `("parse", "extract")`
- `retrieval`: Sciverse and arXiv search/read tools, stages `("retrieve", "parse")` as appropriate
- `survey_review`: query/evidence/screen/gap/matrix tools, stages `("plan", "retrieve", "extract", "screen", "synthesize", "export")`
- `visualization`: image generation, overview, figures, stages `("synthesize", "export")`

- [ ] Run targeted tests.

Run:

```powershell
python -m pytest tests\skills -q
```

Expected: pass.

- [ ] Commit.

Run:

```powershell
git add src/harness/skills src/harness/schemas.py tests/skills
git commit -m "feat: add stage-aware skill manager"
```

---

### Task 2: Complete new_skills Integration

**Files:**
- Modify/Create: `src/harness/skills/adapters/survey_review.py`
- Create: `src/harness/skills/adapters/image_generation.py`
- Modify: `src/harness/skills/adapters/sciverse.py`
- Modify: `src/harness/skills/adapters/arxiv.py`
- Modify: `src/harness/skills/registry.py`
- Add/modify tests under `tests/skills/`

- [ ] Write failing registry test for all new skill tools.

Expected names:

```python
expected = {
    "survey_plan_queries",
    "survey_compact_evidence",
    "survey_build_evidence_registry",
    "survey_extract_evidence",
    "survey_screen_records",
    "survey_synthesize_gaps",
    "survey_build_literature_matrix",
    "generate_research_figure",
}
assert expected <= names
```

- [ ] Run test and confirm failure for missing image/full survey tools.

Run:

```powershell
python -m pytest tests\skills\test_registry.py -q
```

- [ ] Port new_skills `survey_review.py`.

Keep existing enhanced `survey_build_literature_matrix` behavior:

- Default columns include `Source Ref` and `Evidence IDs`.
- Quality report includes `blocking_issues`, `advisory_issues`, and `repair_actions`.
- No title-only source fallback is treated as traceable.

- [ ] Port new_skills `image_generation.py`.

Preserve research-figure parameters:

```text
figure_type
survey_topic
caption
evidence_ids
visual_elements
layout
style
constraints
output_filename
```

Failure behavior:

- Missing API key returns structured `ok: False`.
- Mock mode can produce deterministic SVG or prompt metadata.
- Tool never throws outside `SkillManager.execute`.

- [ ] Absorb enhanced Sciverse descriptions.

Do not change low-level Sciverse request semantics unless tests require it.

- [ ] Absorb arXiv tool-call descriptions.

Keep source code compatible with current `ArxivSource`.

- [ ] Add tests from new_skills.

Minimum:

```powershell
python -m pytest tests\skills\test_survey_review.py tests\skills\test_image_generation.py tests\skills\test_sciverse.py tests\skills\test_arxiv.py -q
```

- [ ] Run full tests.

Run:

```powershell
python -m pytest -q
```

- [ ] Commit.

Run:

```powershell
git add src/harness/skills tests/skills README.md
git commit -m "feat: integrate survey review and research figure skills"
```

---

### Task 3: Add Judge Evaluation Module And CLI Integration

**Files:**
- Create: `src/harness/judge_eval.py`
- Create: `scripts/judge_eval.py`
- Modify: `run_pipeline.py`
- Create/modify: `tests/test_judge_eval.py`
- Create/modify: `tests/test_run_pipeline_judge.py`
- Create: `docs/judge_eval_experiment.md`

- [ ] Port judge tests first.

Use judge_eval branch tests, but adapt `run_pipeline.py` expectations to current CLI.

Important test:

```python
from argparse import Namespace
import run_pipeline

def test_should_run_judge_env_can_be_disabled_by_cli(monkeypatch):
    monkeypatch.setenv("JUDGE_AUTO_EVAL", "1")
    assert run_pipeline._should_run_judge(Namespace(judge=False, no_judge=False)) is True
    assert run_pipeline._should_run_judge(Namespace(judge=True, no_judge=True)) is False
```

- [ ] Run failing tests.

Run:

```powershell
python -m pytest tests\test_judge_eval.py tests\test_run_pipeline_judge.py -q
```

Expected: fail before module/CLI integration.

- [ ] Port `src/harness/judge_eval.py`.

Required behavior:

- Reads `JUDGE_API_BASE_URL`, `JUDGE_API_KEY`, `JUDGE_MODEL`.
- Falls back to `OPENAI_IMAGE_API_BASE_URL`, `OPENAI_IMAGE_API_KEY`.
- Default model: `gpt-5.5`.
- Loads `plan.json`, `report.md`, `evidence.jsonl`, and `literature_matrix.json` if present.
- Writes `judge_report.json` and `judge_report.md` through `evaluate_and_write_survey_artifacts`.

- [ ] Port `scripts/judge_eval.py`.

Keep commands:

```powershell
python scripts\judge_eval.py models
python scripts\judge_eval.py --model gpt-5.5 run --run-dir <dir> --topic "World Models"
```

- [ ] Modify current `run_pipeline.py`.

Add arguments:

```python
parser.add_argument("--judge", action="store_true")
parser.add_argument("--no-judge", action="store_true")
```

Do not remove current args.

After successful `stage == "all"`:

```python
if _should_run_judge(args):
    evaluate_and_write_survey_artifacts(
        run_dir=Path(paths["markdown"]).parent,
        topic=topic,
    )
```

Also run judge after `--stage render` if render produced paths.

- [ ] Run targeted tests.

Run:

```powershell
python -m pytest tests\test_judge_eval.py tests\test_run_pipeline_judge.py -q
```

- [ ] Run a mock pipeline judge smoke.

Run:

```powershell
$env:OUTPUT_DIR='D:\hack_codex\eval_runs\integration_judge_mock'
python run_pipeline.py --topic "World Models" --stage all --offline --judge
```

Expected:

- `judge_report.json` and `judge_report.md` exist if judge API env is configured.
- If judge key is missing, command exits with a clear judge error only when `--judge` is explicit.

- [ ] Commit.

Run:

```powershell
git add src/harness/judge_eval.py scripts/judge_eval.py run_pipeline.py tests docs
git commit -m "feat: add post-run LLM judge evaluation"
```

---

### Task 4: Fix Citation Auditability And Bibliography Mapping

**Files:**
- Create: `src/harness/citations.py`
- Create: `src/harness/bibliography.py`
- Create: `src/harness/audit_citations.py`
- Modify: `src/harness/render/markdown.py`
- Modify: `src/harness/render/html.py`
- Modify: `src/harness/pipeline.py`
- Add tests:
  - `tests/test_citations.py`
  - `tests/test_bibliography.py`
  - `tests/test_audit_citations.py`
  - update `tests/test_render.py`

- [ ] Write failing test that `report.md` exposes evidence-id mapping.

Expected markdown pattern:

```text
## Appendix: citation map
- [1] `paper-id#0`
```

or explicit inline evidence citations:

```text
[paper-id#0]
```

Pick one format and make judge precheck able to parse it.

- [ ] Port/adapt fable5 `citations.py`.

Adapt input from current objects:

- `Evidence`
- `Discovery.papers`
- `PaperCard`
- `SurveyDraft`

Output:

```python
citation_records
evidence_to_citation_no
citation_map
```

- [ ] Port/adapt `bibliography.py`.

Render author-year bibliography if paper metadata is available. Fallback to title/year/source_ref.

- [ ] Port/adapt `audit_citations.py`.

Check:

- Every factual claim citation resolves to an evidence id.
- Every rendered numeric citation maps to evidence id.
- Bibliography rows have traceable source information.

- [ ] Modify renderers.

Markdown and HTML must show:

- Clickable/user-visible numeric citation.
- Hidden or visible mapping to evidence id.
- Appendix citation map.

- [ ] Update judge precheck if needed.

If numeric citations remain, update `judge_eval.citation_precheck` to parse citation map.

- [ ] Run tests.

Run:

```powershell
python -m pytest tests\test_citations.py tests\test_bibliography.py tests\test_audit_citations.py tests\test_render.py tests\test_judge_eval.py -q
```

- [ ] Commit.

Run:

```powershell
git add src/harness/citations.py src/harness/bibliography.py src/harness/audit_citations.py src/harness/render src/harness/pipeline.py tests
git commit -m "feat: add auditable citation mapping"
```

---

### Task 5: Produce Literature Matrix Artifact From Pipeline

**Files:**
- Modify: `src/harness/pipeline.py`
- Modify: `src/harness/render/markdown.py`
- Modify: `src/harness/render/html.py`
- Add tests:
  - `tests/test_literature_matrix_pipeline.py`
  - update `tests/test_pipeline_e2e.py`

- [ ] Write failing test that `run_all` writes `literature_matrix.json`.

Expected:

```python
paths = pipeline.run_all("World Models")
matrix_path = tmp_path / "out" / "literature_matrix.json"
assert matrix_path.exists()
matrix = json.loads(matrix_path.read_text())
assert matrix["row_count"] > 0
assert "Source Ref" in matrix["columns"]
assert "Evidence IDs" in matrix["columns"]
```

- [ ] Build matrix records from current artifacts.

Use:

- `Discovery.papers`
- `Cards.cards`
- `Evidence` list
- `TaxonomyResult.labels` if useful

Record fields:

```text
title, authors, year, venue, doi, arxiv_id, doc_id, source_ref,
domain, model_family, representation, task, benchmark, evaluation,
finding, limitation, evidence_ids
```

- [ ] Call `survey_build_literature_matrix` deterministically from pipeline.

Do not require LLM tool call for matrix artifact.

- [ ] Render matrix in Markdown/HTML.

Replace basic Title/Year/Venue table or add new “Literature Matrix” section before paper cards.

- [ ] Run tests.

Run:

```powershell
python -m pytest tests\test_literature_matrix_pipeline.py tests\test_pipeline_e2e.py tests\test_render.py tests\test_judge_eval.py -q
```

- [ ] Commit.

Run:

```powershell
git add src/harness/pipeline.py src/harness/render tests
git commit -m "feat: write grounded literature matrix artifact"
```

---

### Task 6: Add Composite Source Fault Tolerance

**Files:**
- Modify: `src/harness/sources.py`
- Modify: `src/harness/skills/adapters/arxiv.py`
- Add tests:
  - `tests/test_sources.py`
  - `tests/skills/test_arxiv.py`

- [ ] Write failing test for arXiv timeout not killing `CompositeSource`.

Test shape:

```python
class FailingSource:
    SOURCE_NAME = "arxiv"
    def search_papers(self, queries, limit):
        raise requests.ReadTimeout("arxiv timed out")

class WorkingSource:
    SOURCE_NAME = "sciverse"
    def search_papers(self, queries, limit):
        return [PaperRef(paper_id="p1", title="ok")]

source = CompositeSource([WorkingSource(), FailingSource()], logger=logger)
assert [p.paper_id for p in source.search_papers(["q"], 10)] == ["p1"]
```

- [ ] Implement per-source exception guard.

In `CompositeSource.search_papers`:

```python
for source in self.sources:
    try:
        combined.extend(source.search_papers(queries, limit))
    except Exception as exc:
        self.logger.warning("%s search failed; continuing: %s", type(source).__name__, exc)
```

- [ ] Update arXiv client tool boundary.

Catch `requests.Timeout`, `requests.RequestException`, and return:

```python
{"ok": False, "error_type": "Timeout", "retryable": True, "message": "..."}
```

- [ ] Run tests.

Run:

```powershell
python -m pytest tests\test_sources.py tests\skills\test_arxiv.py -q
```

- [ ] Commit.

Run:

```powershell
git add src/harness/sources.py src/harness/skills/adapters/arxiv.py tests
git commit -m "fix: tolerate partial source failures"
```

---

### Task 7: Add Single-Run Stage Memory And Artifact Trail

**Files:**
- Create: `src/harness/artifacts.py`
- Create: `src/harness/stage_memory.py`
- Modify: `src/harness/pipeline.py`
- Add tests:
  - `tests/test_artifacts.py`
  - `tests/test_stage_memory.py`

- [ ] Write failing test for stage memory artifact.

Expected file:

```text
stage_memory.json
```

Expected keys:

```json
{
  "plan": {...},
  "discovery": {...},
  "evidence": {...},
  "cards": {...},
  "taxonomy": {...},
  "verification": {...}
}
```

- [ ] Port a minimal `RunArtifacts`.

Functions:

```python
write_json(name, payload)
write_jsonl(name, rows)
write_text(name, text)
path(name)
index()
```

- [ ] Implement `StageMemory`.

Do not search across previous runs. No long-term memory default.

Methods:

```python
record_stage(name, summary, artifact_paths)
write(path)
as_context(max_chars=...)
```

- [ ] Wire pipeline after each stage.

Stage memory records summary counts only, not full evidence text.

- [ ] Run tests.

Run:

```powershell
python -m pytest tests\test_artifacts.py tests\test_stage_memory.py tests\test_pipeline_e2e.py -q
```

- [ ] Commit.

Run:

```powershell
git add src/harness/artifacts.py src/harness/stage_memory.py src/harness/pipeline.py tests
git commit -m "feat: add single-run stage memory"
```

---

### Task 8: Port Overview Image Generation

**Files:**
- Create: `src/harness/llm/gpt_image.py`
- Create: `src/harness/agents/overview_image.py`
- Modify: `src/harness/config.py`
- Modify: `.env.example`
- Modify: `src/harness/pipeline.py`
- Modify: `src/harness/render/html.py`
- Modify: `src/harness/render/markdown.py`
- Add tests:
  - `tests/test_overview_image_agent.py`

- [ ] Write failing tests adapted to current schemas.

Test should use:

- `VerifiedSurvey`
- `TaxonomyResult`
- `Cards`
- `Evidence`

Expected:

- Mock mode writes `overview/overview.svg`.
- Live mode client failure returns no image and does not crash.
- Prompt metadata includes taxonomy/cards/evidence ids.

- [ ] Port `gpt_image.py`.

Config:

```text
OPENAI_API_KEY
OPENAI_IMAGE_MODEL=gpt-image-2
OPENAI_IMAGE_SIZE
OPENAI_IMAGE_TIMEOUT_SECONDS
ENABLE_OVERVIEW_IMAGE
```

Fallbacks:

- Allow `OPENAI_IMAGE_API_KEY`.
- Allow `OPENAI_IMAGE_API_BASE_URL` / `OPENAI_API_BASE_URL`.

- [ ] Port `overview_image.py`.

Adapter inputs:

```python
build_overview_image(
    topic: str,
    verified: VerifiedSurvey,
    taxonomy: TaxonomyResult,
    cards: Cards,
    evidences: list[Evidence],
    output_dir: Path,
)
```

- [ ] Wire optional stage.

Add CLI:

```text
--overview
--no-overview
```

Default controlled by `ENABLE_OVERVIEW_IMAGE`.

- [ ] Render overview safely.

Only render local `overview/overview.png` or `overview/overview.svg`.

- [ ] Run tests.

Run:

```powershell
python -m pytest tests\test_overview_image_agent.py tests\test_render.py -q
```

- [ ] Commit.

Run:

```powershell
git add src/harness/llm/gpt_image.py src/harness/agents/overview_image.py src/harness/config.py .env.example src/harness/pipeline.py src/harness/render tests
git commit -m "feat: add optional overview image generation"
```

---

### Task 9: Port Paper Figure Extraction And Safe Asset Routing

**Files:**
- Create: `src/harness/agents/figures.py`
- Create: `src/harness/web/assets.py`
- Modify: `src/harness/schemas.py`
- Modify: `src/harness/pipeline.py`
- Modify: `src/harness/render/html.py`
- Add tests:
  - `tests/test_figures_agent.py`
  - `tests/test_web_assets.py`
  - `tests/test_web_render.py`

- [ ] Add `FigureItem` and `FigureCollection` with current-compatible fields.

Minimum fields:

```python
figure_id: str
paper_id: str
image_path: str
caption: str = ""
section: str = ""
source: str = ""
figure_type: str = ""
evidence_ids: list[str] = []
selected: bool = False
relevance_score: float = 0.0
metadata: dict[str, Any] = {}
```

- [ ] Port figure tests from `feat/overview-image`.

Adapt to current `PaperRef`, `Discovery`, `Evidence`, `TaxonomyResult`.

- [ ] Port `FigureAgent`.

Supported extraction sources:

- MinerU result figures/images.
- Paper `pdf_path`/`pdf_url` when available.
- Sciverse `read_content` Markdown image references.

Selection:

- Score by caption/section/evidence/taxonomy terms.
- Select max 3.
- Failure should log warning and continue.

- [ ] Port safe asset routing.

Rules:

- Allow only `figures/` and `overview/`.
- Reject `../`.
- Reject absolute filesystem paths.
- Reject `http://` and `https://`.
- Reject `data:`.
- Reject dangerous SVG unless explicitly sanitized or generated by mock.

- [ ] Wire optional `--figures`.

Default controlled by `ENABLE_PAPER_FIGURES=false`.

- [ ] Run tests.

Run:

```powershell
python -m pytest tests\test_figures_agent.py tests\test_web_assets.py tests\test_web_render.py tests\test_render.py -q
```

- [ ] Commit.

Run:

```powershell
git add src/harness/agents/figures.py src/harness/web/assets.py src/harness/schemas.py src/harness/pipeline.py src/harness/render tests
git commit -m "feat: add paper figure extraction"
```

---

### Task 10: Add Author Normalization

**Files:**
- Create: `src/harness/utils/authors.py`
- Modify: `src/harness/sources.py`
- Add tests:
  - `tests/test_authors.py`
  - update `tests/test_sources.py`

- [ ] Port tests from `feat/overview-image`.

Cover:

- duplicate names
- initials
- inverted names
- numeric/metadata pollution
- empty values

- [ ] Port `utils/authors.py`.

Expose:

```python
normalize_author_name(value: str) -> str
dedupe_authors(values: list[Any]) -> list[str]
```

- [ ] Apply in Sciverse and arXiv `PaperRef` creation.

Use in:

- `SciverseSource`
- `ArxivSource`

- [ ] Run tests.

Run:

```powershell
python -m pytest tests\test_authors.py tests\test_sources.py tests\test_arxiv_source.py -q
```

- [ ] Commit.

Run:

```powershell
git add src/harness/utils/authors.py src/harness/sources.py tests
git commit -m "fix: normalize paper authors"
```

---

### Task 11: Optional Bounded Review Orchestrator

**Files:**
- Create: `src/harness/agent_orchestrator.py`
- Add tests:
  - `tests/test_agent_orchestrator.py`
- Optional later modify:
  - `src/harness/pipeline.py`
  - `src/harness/config.py`

- [ ] Port fable5 tests for bounded review loop.

Mock `AgentLoop.run` to return writer/critic/verifier outputs.

- [ ] Port `BoundedReviewOrchestrator`.

Keep isolated. Do not enable in default pipeline.

- [ ] Add optional config only if needed.

Suggested env:

```text
ENABLE_REVIEW_LOOP=false
REVIEW_MAX_ROUNDS=2
```

- [ ] Run tests.

Run:

```powershell
python -m pytest tests\test_agent_orchestrator.py -q
```

- [ ] Commit.

Run:

```powershell
git add src/harness/agent_orchestrator.py tests/test_agent_orchestrator.py
git commit -m "feat: add optional bounded review orchestrator"
```

---

### Task 12: Final Integration Verification

**Files:**
- Modify: `README.md`
- Modify: `.env.example`
- Possibly modify: `requirements.txt`, `requirements-dev.txt`, `requirements-pdf.txt`

- [ ] Run full unit tests.

Run:

```powershell
python -m pytest -q
```

Expected: all tests pass.

- [ ] Run offline end-to-end.

Run:

```powershell
$env:OUTPUT_DIR='D:\hack_codex\eval_runs\integration_offline'
python run_pipeline.py --topic "World Models" --stage all --offline --judge --no-overview
```

Expected:

- `report.md`
- `report.html`
- `literature_matrix.json`
- `judge_report.json` and `judge_report.md` if judge API key is configured or mock judge is used in tests.

- [ ] Run live Sciverse smoke.

Run:

```powershell
$env:HTTPS_PROXY='http://127.0.0.1:10808'
$env:HTTP_PROXY='http://127.0.0.1:10808'
$env:OUTPUT_DIR='D:\hack_codex\eval_runs\integration_live_sciverse'
$env:DISCOVER_MAX_PAPERS='8'
$env:EVIDENCE_TOP_K='4'
$env:INTERN_S2_THINKING_MODE='false'
$env:INTERN_S2_MAX_CONCURRENCY='3'
python run_pipeline.py --topic "World Models" --stage all --source sciverse --lang en --judge --no-overview
```

Expected:

- Pipeline completes.
- Judge report exists.
- No crash from optional modules.

- [ ] Run live both-source smoke.

Run:

```powershell
$env:OUTPUT_DIR='D:\hack_codex\eval_runs\integration_live_both'
python run_pipeline.py --topic "World Models" --stage all --source both --lang en --no-overview
```

Expected:

- arXiv 429/timeout logs warnings only.
- Sciverse results still allow completion.

- [ ] Run image mock smoke.

Run:

```powershell
$env:OUTPUT_DIR='D:\hack_codex\eval_runs\integration_overview_mock'
$env:ENABLE_OVERVIEW_IMAGE='1'
$env:OPENAI_IMAGE_API_KEY=''
python run_pipeline.py --topic "World Models" --stage all --offline --overview
```

Expected:

- Mock SVG/metadata is written, or overview failure is non-fatal according to tests.

- [ ] Update README.

Include:

- Modern skill manager and progressive disclosure.
- Literature matrix artifact.
- Judge eval usage.
- Optional overview/figures.
- Source failure tolerance.
- Env vars.

- [ ] Commit final docs and integration polish.

Run:

```powershell
git add README.md .env.example requirements*.txt docs
git commit -m "docs: document integrated survey harness workflow"
```

---

## Known Conflict Risks And Resolutions

### Pipeline Conflicts

Risk: fable5, feat/overview-image, feat/web-ui, and feat/llm-quality-upgrades all contain alternate `pipeline.py` implementations.

Resolution:

- Never copy those files wholesale.
- Port only callable helpers/classes.
- Wire optional features into current stage methods with small hooks.

### Schema Conflicts

Risk: fable5 schemas use `EvidenceCard`, `SectionDraft`, `SurveyRunResult`; current base uses `Evidence`, `PaperCard`, `SurveyDraft`, `VerifiedSurvey`.

Resolution:

- Do not import fable5 schema names into current pipeline unless isolated.
- For citation/memory modules, write adapters from current data classes.
- Add only shared infrastructure schemas (`SkillManifest`, `FigureItem`) with defaults.

### Skill ToolSpec Compatibility

Risk: existing adapters instantiate `ToolSpec` without group/stage fields.

Resolution:

- Add default values to `ToolSpec`.
- Existing call sites remain valid.

### Judge Integration

Risk: judge branch `run_pipeline.py` only supports `plan`.

Resolution:

- Port judge logic only.
- Reimplement CLI flags in current `run_pipeline.py`.

### arXiv Source Stability

Risk: current `both` source can crash on arXiv timeout/429.

Resolution:

- Add per-source exception guard in `CompositeSource`.
- Keep Sciverse as evidence-rich fallback.

### Image Security

Risk: rendering extracted images can allow path traversal, external links, data URI, or unsafe SVG.

Resolution:

- Port safe asset routing before rendering figures.
- Tests must reject unsafe paths.

### Long-Term Memory Scope

Risk: fable5 memory introduces cross-run behavior the user does not currently need.

Resolution:

- Implement single-run stage memory only.
- Keep long-term retrieval disabled and out of planner context unless explicitly requested later.

---

## Success Criteria

- `python -m pytest -q` passes.
- Latest `feature/evidence-grounded-survey` base features remain intact:
  - context compaction
  - PDF print
  - web UI
  - Sciverse/arXiv source selection
  - evidence-grounded pipeline
- Skill manager supports manifest-first, stage-aware, context-budget-aware loading.
- Default skill registry includes:
  - MinerU
  - Sciverse
  - arXiv
  - survey review tools
  - literature matrix
  - research figure/image skill
- Pipeline writes:
  - `report.md`
  - `report.html`
  - `evidence.jsonl`
  - `literature_matrix.json`
  - `judge_report.json` / `judge_report.md` when judge is enabled.
- Judge precheck sees nonzero known citations after citation-map work.
- `--source both` no longer fails when arXiv rate-limits/timeouts.
- Optional overview/figures never block the core survey pipeline.

---

## Recommended Commit Sequence

1. `chore: prepare evidence-grounded integration base`
2. `feat: add stage-aware skill manager`
3. `feat: integrate survey review and research figure skills`
4. `feat: add post-run LLM judge evaluation`
5. `feat: add auditable citation mapping`
6. `feat: write grounded literature matrix artifact`
7. `fix: tolerate partial source failures`
8. `feat: add single-run stage memory`
9. `feat: add optional overview image generation`
10. `feat: add paper figure extraction`
11. `fix: normalize paper authors`
12. `feat: add optional bounded review orchestrator`
13. `docs: document integrated survey harness workflow`

---

## Defer Until Later

- Full fable5 pipeline replacement.
- Full FastAPI migration from `feat/web-ui`.
- Long-term cross-run memory injection into planner.
- LLM-quality-upgrades wholesale agent rewrite.
- Enabling review loop by default.
- Enabling live image generation by default.
