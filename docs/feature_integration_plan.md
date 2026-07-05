# feature/evidence-grounded-survey 多分支特性集成计划

日期：2026-07-05  
目标分支：`feature/evidence-grounded-survey` 当前 `d43b21d`

本计划基于目标分支当前代码，以及以下远端分支的只读对比：

- `origin/fable5`：`0bf6656`
- `origin/new_skills`：`2ec4c4b`
- `origin/judge_eval`：`13b2cd`
- `origin/feat/overview-image`：`0641a3d`

## 结论摘要

不要对任何候选分支做整包 merge。`fable5`、`new_skills`、`judge_eval` 都来自更早的 survey pipeline 形态，会删除或替换目标分支的 `discovery/evidence/cards/taxonomy/write/verify/render` 主干；`feat/overview-image` 也依赖旧的 `PaperCollection/SynthesisOutput/FinalSurvey` schema。正确策略是：保留目标分支的证据绑定主线，按模块手工移植，所有新增能力通过 additive schema、adapter、stage wrapper 接入。

推荐最终主流程：

```text
plan -> discover -> cards/evidence -> taxonomy -> figures -> write -> verify -> overview -> render -> judge(optional)
```

其中 `figures` 和 `overview` 是新增 stage；`judge` 推荐作为 `--judge`/`JUDGE_AUTO_EVAL=1` 触发的 post-render 评测步骤，也可以补一个独立 `--stage judge` 方便调试。

## 目标分支现状

目标分支当前主干是：

- CLI：`run_pipeline.py`
- Pipeline：`src/harness/pipeline.py`
- Stages：`plan`, `discover`, `cards`, `taxonomy`, `write`, `verify`, `render`, `all`
- 核心 artifacts：`plan.json`, `discovery.json`, `evidence.jsonl`, `cards.json`, `taxonomy.json`, `draft.json`, `verified.json`, `report.html`, `report.md`
- 核心 schema：`PlanOutput`, `PaperRef`, `Discovery`, `Evidence`, `PaperCard`, `Cards`, `TaxonomyResult`, `SurveyDraft`, `VerifiedSurvey`
- Source 支持：fixture、Sciverse、arXiv、Sciverse+arXiv composite
- 已有能力：citation enrichment、quality+recency ranking、arXiv fulltext via MinerU、prompt compaction、并发卡片/写作/验证、HTML/PDF print render

一个需要优先处理的当前不一致：`tests/test_agent_loop.py` 已经用 `ToolSpec(..., stage_tags=("survey",))`，但当前 `src/harness/skills/types.py` 的 `ToolSpec` 还没有 `stage_tags` 字段。这说明 `fable5` 的 skill infrastructure 应该作为第一阶段基础设施合入，否则后续 skill adapter 注册会继续漂移。

## 全局集成原则

1. 不覆盖目标分支主干 pipeline。候选分支里的 `pipeline.py`, 旧 `schemas.py` 主体、旧 server、旧 reader/synthesizer/writer/verifier 框架都不能直接替换目标分支。
2. Schema 只做 additive 扩展。新增 `FigureItem`, `FigureCollection`, `OverviewImage`, `SkillManifest`, judge report 等模型；不要重命名或移除现有 `Evidence`, `VerifiedSurvey`, `TaxonomyResult` 字段。
3. 所有新增 stage 必须 fail-open。图片抽取、overview 图片生成、judge eval 都不能阻塞基础 survey report 输出。
4. Citation/audit 以目标分支 `Evidence.evidence_id` 为事实锚点。不得引入和目标分支冲突的 `EvidenceCard/SectionDraft` 主 schema。
5. CLI 保留目标分支参数：`--offline`, `--source`, `--lang`, `--arxiv-fulltext`, `--inject-false-claim`。只追加 `figures`, `overview`, judge 相关参数。
6. 测试必须覆盖 mock/offline 路径。Live API 相关测试使用 fake session/client，不依赖真实 key。

## 目标 CLI 设计

保留现有参数，并追加：

```text
--stage {plan,discover,cards,taxonomy,figures,write,verify,overview,render,judge,all}
--judge
--no-judge
```

环境变量：

```text
JUDGE_AUTO_EVAL=1
JUDGE_MODEL=gpt-5.5
JUDGE_API_BASE_URL=...
JUDGE_API_KEY=...

OPENAI_API_KEY=...
OPENAI_IMAGE_API_BASE_URL=...
OPENAI_IMAGE_MODEL=gpt-image-2
OPENAI_IMAGE_SIZE=1536x1024
OPENAI_IMAGE_QUALITY=medium
OPENAI_IMAGE_TIMEOUT_SECONDS=120
ENABLE_OVERVIEW_IMAGE=true
```

期望行为：

```bash
python run_pipeline.py --topic "World Models" --stage all --source sciverse --judge
```

应输出基础报告：

- `report.html`
- `report.md`

并在 judge 开启时额外输出：

- `judge_report.json`
- `judge_report.md`

Judge 开关优先级：

1. `--no-judge`：强制关闭
2. `--judge`：强制开启
3. `JUDGE_AUTO_EVAL=1`：默认开启
4. 其他情况默认关闭

## 分支合并计划

### 1. `fable5`：只摘现代化基础设施

禁止合入：

- `src/harness/pipeline.py`
- 旧 `schemas.py` 主体
- 旧 `server.py` / web server
- 删除目标分支核心模块的任何 diff

优先移植：

| 模块 | 处理方式 | 目标适配 |
| --- | --- | --- |
| `src/harness/skills/types.py` | 手工扩展 | 给 `ToolSpec` 增加 `version`, `group`, `stage_tags`, `enabled`，提供默认值保持旧调用兼容 |
| `src/harness/skills/manager.py` | 手工替换/融合 | 引入 `SUPPORTED_STAGE_TAGS`, `bundle_catalog`, `rank_bundles`, `budgeted_bundle_names`, `openai_tools(stage, bundle_names)`, `manifest`; 保留当前 `execute` 返回协议 |
| `src/harness/skills/context.py` | 新增 | 作为 manifest-first、context-budget-aware skill context 注入基础 |
| `src/harness/schemas.py` 中 `SkillManifestEntry`, `SkillManifest` | 只复制这两个类 | 放在 schemas 末尾，不引入 fable5 的旧 survey schema |
| `src/harness/agent_loop.py` | 融合 | 支持 `stage`/`bundle_names`，但默认行为保持当前 agent loop 可用 |
| `src/harness/agent_orchestrator.py` | 新增但后置接线 | bounded writer/critic/verifier review loop 先作为独立工具，不进默认 pipeline |
| `src/harness/artifacts.py` | 新增/借鉴 | 可用于后续统一 run artifacts 写入，但不要一次性重构现有 `_p()`/`write_json` |
| `citations.py`, `bibliography.py`, `audit_citations.py` | 改造后移植 | 以目标分支 `Discovery/Evidence/VerifiedSurvey` 为输入重写适配层 |
| `memory.py`, `retrieval_index.py` | 不做长期 memory | 可改造成单次 run 内 evidence ledger / audit trail，不默认跨 run 检索 |

关键冲突点：

- fable5 的 citation 模块依赖 `EvidenceCard`, `SectionDraft`, `CitationRecord`, `CitationMention`, `AuditFinding`，这些不是目标分支的 schema。不能直接接入渲染或 verifier。
- fable5 的 `AgentLoop` 使用 `extract_json` 从 planner 导入，目标分支有 `src/harness/agents/planner.py` 中的相关逻辑，需要确认 import 不形成循环。
- `SUPPORTED_STAGE_TAGS` 需要加入目标分支 stage：`discover`, `cards`, `taxonomy`, `write`, `verify`, `render`, `figures`, `overview`, `judge`。保留 fable5 的 `retrieve/parse/extract/screen/synthesize/export/repair/survey`，避免新旧 skill tag 不兼容。

第一阶段验收：

- `tests/test_agent_loop.py` 通过，`ToolSpec(stage_tags=...)` 不再报错。
- `tests/skills/test_registry.py` 通过，默认 skill manager 仍注册 MinerU/Sciverse/arXiv。
- 新增 manager tests：重复注册、stage mismatch、bundle budget、manifest call_count。

### 2. `new_skills`：合最新版 skill adapters，按目标底座适配

优先合入：

- `src/harness/skills/adapters/image_generation.py`
- `src/harness/skills/adapters/survey_review.py`
- `src/harness/skills/adapters/sciverse.py` 的增强描述和 InvalidDocId guard
- `src/harness/skills/adapters/arxiv.py` 的工具描述和调用引导
- `tests/skills/test_image_generation.py`
- `tests/skills/test_survey_review.py`

适配细节：

1. `survey_review.py` 可以基本完整移植。尤其保留最新版 `survey_build_literature_matrix` 的能力：
   - `group_by`
   - `recommend_columns`
   - `quality_report`
   - `evidence_ids` / `source_ref` preservation
2. `image_generation.py` 使用 OpenAI-compatible Responses API 和 `requests`，比 `feat/overview-image` 的 SDK 路径更轻。建议保留这个作为 tool skill，不强制新增 `openai` 依赖。
3. Registry 更新为：

   ```python
   for tool in [
       *build_mineru_tools(),
       *build_sciverse_tools(),
       *build_arxiv_tools(),
       *build_survey_review_tools(),
       *build_image_generation_tools(),
   ]:
       manager.register_tool(tool)
   ```

4. 为每个 tool 设置 `group` 和 `stage_tags`：
   - Sciverse/arXiv/MinerU：`group="retrieval"`，`stage_tags=("discover", "cards", "figures", "survey")`
   - `survey_review`：`group="review"`，`stage_tags=("plan", "discover", "cards", "taxonomy", "write", "verify", "survey")`
   - `generate_research_figure`：`group="image"`，`stage_tags=("figures", "overview", "render", "survey")`

关键冲突点：

- 当前目标分支 arXiv adapter 已经比 `new_skills` 多 `journal_ref`、`comment`、`primary_category` 解析。移植时只吸收描述和 schema，不回退解析能力。
- `new_skills` 分支也会删除目标分支大量 pipeline 文件，所以不能 cherry-pick 整 commit。
- `image_generation.py` 和 `overview_image.py` 都会涉及 image API。两者定位不同：前者是通用 research figure tool，后者是 pipeline overview stage。配置命名要统一，避免两套 key/base/model。

第二阶段验收：

- `tests/skills/test_survey_review.py`
- `tests/skills/test_image_generation.py`
- `tests/skills/test_sciverse.py`
- `tests/skills/test_arxiv.py`
- `tests/skills/test_registry.py`

### 3. `feat/overview-image`：合图片模块，但重映射 schema

优先合入模块：

- `src/harness/agents/overview_image.py`
- `src/harness/llm/gpt_image.py`
- `src/harness/agents/figures.py`
- `src/harness/web/assets.py`
- `src/harness/utils/authors.py`
- 图片相关测试：
  - `tests/test_overview_image_agent.py`
  - `tests/test_figures_agent.py`
  - `tests/test_web_assets.py`
  - `tests/test_web_render.py` 中图片安全相关用例
  - `tests/test_authors.py`

#### 3.1 Schema 适配

从 overview 分支只复制新增模型：

```python
class FigureItem(BaseModel): ...
class FigureCollection(BaseModel): ...
class OverviewImage(BaseModel): ...
```

不要复制：

- `Paper`
- `PaperCollection`
- `EvidenceChunk`
- `EvidenceLedger`
- `SynthesisOutput`
- `FinalSurvey`
- 旧 `SurveyDraft`
- 旧 `VerificationReport`

目标分支适配输入：

| overview 分支旧输入 | 目标分支新输入 |
| --- | --- |
| `PaperCollection` | `Discovery.papers: list[PaperRef]` |
| `EvidenceLedger` | `list[Evidence]` |
| `SynthesisOutput` | `TaxonomyResult` + `Cards` |
| `FinalSurvey.markdown` | `VerifiedSurvey` + `report.md` 或 render 前 markdown fragment |
| `VerificationReport` | `VerifiedSurvey.summary` + `verdicts` |

#### 3.2 Figures stage

新增：

```python
HarnessPipeline.run_figures(topic, discovery=None, evidences=None, taxonomy=None, cards=None) -> FigureCollection
```

输入优先级：

1. `discovery.json`
2. `evidence.jsonl`
3. `taxonomy.json`
4. `cards.json`

输出：

- `figures.json`
- `figures/figure_001.png|jpg|webp|svg`

抽图来源：

- MinerU result 中的 image/caption/page/section
- paper 的 PDF path 或 URL
- arXiv paper：可从 `PaperRef.arxiv_id` 推导 `https://arxiv.org/pdf/{arxiv_id}`
- Sciverse `read_content` 中 Markdown 图片引用，再通过 `sciverse_get_resource` 下载

选择逻辑：

- 最多选 3 张代表图。
- 用 caption、section、paper title/abstract、evidence、taxonomy roots/timeline/cards 计算相关性。
- 每个目标章节最多选一张，优先 taxonomy/method/comparison/challenge 类型。
- 无图或抽图失败时写空 `FigureCollection`，pipeline 继续。

目标分支需要新增的 schema 字段可以保持最小化：

- `FigureItem.paper_id`
- `FigureItem.image_path`
- `FigureItem.caption`
- `FigureItem.source`
- `FigureItem.figure_type`
- `FigureItem.selected`
- `FigureItem.selected_for_section`
- `FigureItem.relevance_score`
- `FigureItem.metadata`

#### 3.3 Overview stage

新增：

```python
HarnessPipeline.run_overview(topic, verified=None, taxonomy=None, cards=None, figures=None) -> OverviewImage
```

输出：

- `overview_image.json`
- `overview/overview.png` live mode
- `overview/overview.svg` mock mode
- `overview/overview_prompt.txt`

行为：

- `--offline` 或 `--mock` 时生成 mock SVG。
- `ENABLE_OVERVIEW_IMAGE=false` 或缺少 API key 时写 `overview_image.json`，source 为 `skipped`。
- live 失败时 source 为 `failed`，记录 sanitized error，不中断 render。
- prompt 只使用目标分支 artifacts：topic、taxonomy roots、timeline、cards summary、selected figures captions、verified summary。不得复制旧 `SynthesisOutput` 假设。

#### 3.4 Render 和资产安全

目标分支当前 HTML 是自包含 report，但图片 artifact 必然是相对路径。建议在 `src/harness/render/html.py` 和 `markdown.py` 中添加受控图片区块：

- Overview image：报告标题后或 Survey 前。
- Selected figures：Taxonomy 后或 Survey 前，作为 "Representative Figures"。

必须先接入 `src/harness/web/assets.py` 的安全函数或等价函数：

- 只允许 `figures/` 和 `overview/`
- 禁止 `..`
- 禁止绝对路径
- 禁止外链 URL
- 禁止 `data:` URI
- 只允许 `.png`, `.jpg`, `.jpeg`, `.webp`, `.svg`
- SVG 必须过 `is_safe_svg`，拒绝 `<script>`, `foreignObject`, event handler, `javascript:`

目标分支不需要迁移 overview 分支的 FastAPI web UI；只迁移安全函数和测试。

#### 3.5 作者去重

合入：

- `src/harness/utils/authors.py`
- `tests/test_authors.py`

接入点：

- `SciverseSource._to_paper_ref`
- `ArxivSource._to_paper_ref`
- render 中作者展示或未来 bibliography 生成

避免把作者字符串拆坏的策略：

- `Last, First` 识别后规范成 `First Last`
- `A. Smith` 和 `Alice Smith` 去重
- 分号和 `and` 拆分
- 不对机构名做激进拆分

第三阶段验收：

- `tests/test_authors.py`
- `tests/test_figures_agent.py`
- `tests/test_overview_image_agent.py`
- `tests/test_web_assets.py`
- 目标分支 `tests/test_render.py` 扩展图片安全断言
- offline `HarnessPipeline.run_all()` 产出 `figures.json`, `overview_image.json`, `report.html`, `report.md`

### 4. `judge_eval`：合评测模块，重接目标 CLI

可直接移植并改造：

- `src/harness/judge_eval.py`
- `scripts/judge_eval.py`
- `tests/test_judge_eval.py`
- `docs/judge_eval_experiment.md`

注意：需求里提到 `tests/test_run_pipeline_judge.py`，但当前 `origin/judge_eval` 分支没有这个文件。需要在目标分支补写。

不要合入：

- `origin/judge_eval:run_pipeline.py`
- `origin/judge_eval:src/harness/pipeline.py`

原因：该分支基于旧的 plan-only pipeline，直接覆盖会破坏目标分支全流程。

目标适配：

1. `load_survey_artifacts(run_dir)` 增强为读取目标 artifacts：
   - `plan.json`
   - `discovery.json`
   - `cards.json`
   - `taxonomy.json`
   - `evidence.jsonl`
   - `verified.json`
   - `report.md`
   - `figures.json` 可选
   - `overview_image.json` 可选
   - `citation_audit.json` 可选
   - `literature_matrix.json` 可选
2. 新增 `render_judge_markdown(result)`：
   - overall score
   - rubric scores
   - findings by severity
   - repair actions
   - loaded artifacts
   - model metadata
3. `evaluate_survey_artifacts(...)` 返回 JSON dict，同时调用方可以写 `.json` 和 `.md`。
4. Pipeline 或 CLI 新增 post-render helper：

   ```python
   def run_judge(self, topic: str) -> dict[str, str]:
       result = evaluate_survey_artifacts(run_dir=self.settings.output_dir, topic=topic)
       write_json(output_dir / "judge_report.json", result)
       write_text(output_dir / "judge_report.md", render_judge_markdown(result))
       return {"judge_json": ..., "judge_markdown": ...}
   ```

Judge prompt 重点：

- citation support
- source relevance
- coverage
- synthesis quality
- matrix quality
- organization
- figure/overview safety 不作为主要分数，但可检查是否误导、是否声明 AI-generated overview

第四阶段验收：

- `tests/test_judge_eval.py`
- 新增 `tests/test_run_pipeline_judge.py`：
  - `--judge` 触发 `judge_report.json` 和 `judge_report.md`
  - `JUDGE_AUTO_EVAL=1` 自动触发
  - `--no-judge` 覆盖环境变量
  - `JUDGE_MODEL` 传入 client
  - fake client，不访问网络

## Citation audit 设计

这是 `fable5` 最值得借鉴但也最需要改造的部分。目标分支当前最大价值锚点是 `Evidence.evidence_id`，所以 audit 需要围绕 evidence chain，而不是旧 `CitationRecord` 主导。

建议新增 artifacts：

- `citation_audit.json`
- `references.json`
- `references.bib`
- `references.csl.json`

建议新增/改造函数：

```python
build_reference_records(discovery: Discovery, evidences: list[Evidence]) -> list[ReferenceRecord]
build_claim_citation_mentions(verified: VerifiedSurvey) -> list[ClaimCitationMention]
audit_evidence_citations(discovery, evidences, verified) -> CitationAuditReport
```

最低可行 audit 检查：

- 每个 claim citation 是否存在于 `evidence.jsonl`
- citation 的 `paper_id` 是否存在于 `discovery.json`
- uncited factual claim 是否已由 verifier 标注
- 同一 DOI/title 是否产生重复 reference key
- 参考文献是否缺 title/authors/year/doi/url
- bibliography entry 是否未被任何 claim 使用
- evidence 的 `doc_id/offset/page/source_kind` 是否足够可追踪
- unsupported/overclaim 是否仍被 render 成普通 supported 样式

不要在第一轮引入长期 memory。`memory.py/retrieval_index.py` 可以改成 run-local audit index：

```text
outputs/audit_trail/
  semantic_index.json
  embedding_cache.json
  stage_events.jsonl
```

默认关闭跨 run 读取，避免旧错误污染新综述。

## Pipeline 接线细节

新增 loaders：

```python
_load_figures_optional() -> FigureCollection | None
_load_overview_optional() -> OverviewImage | None
_load_or_run_figures(topic) -> FigureCollection
_load_or_run_overview(topic) -> OverviewImage
```

更新 `run_render(...)`：

```python
def run_render(..., figures: FigureCollection | None = None, overview: OverviewImage | None = None):
    figures = figures if figures is not None else self._load_figures_optional()
    overview = overview if overview is not None else self._load_overview_optional()
    render_html(..., figures=figures, overview=overview, output_dir=self.settings.output_dir)
    render_markdown(..., figures=figures, overview=overview)
```

更新 `run_all(...)`：

```text
plan
discover
cards
taxonomy
figures
write
verify
overview
render
judge if enabled
```

Stage 单独运行规则：

- `--stage figures`：缺少 `discovery/cards/taxonomy/evidence` 时自动运行前置 stage 或给出清晰错误。建议沿用目标分支现有 `_require` 风格，第一轮不自动全量补跑，避免用户误触 live API。
- `--stage overview`：缺少 `verified/taxonomy/cards` 时提示先跑 `verify` 或 `all`。
- `--stage render`：如果 `figures.json` 或 `overview_image.json` 不存在，跳过图片，不失败。
- `--stage judge`：缺少 `report.md/evidence.jsonl/verified.json` 时提示先跑 `render` 或 `all`。

## 实施顺序

### Phase 0：保护现场

- 记录当前 `git status`。
- 不触碰未跟踪的 `(1).env` 和 `inputs/`。
- 先跑当前相关最小测试，确认基线问题：
  - `pytest tests/test_agent_loop.py tests/skills/test_registry.py`

### Phase 1：Skill infrastructure

- 扩展 `ToolSpec`。
- 融合 `SkillManager`。
- 新增 `skills/context.py`。
- 新增 `SkillManifestEntry/SkillManifest`。
- 适配 `AgentLoop`。
- 修 tests。

### Phase 2：new_skills adapters

- 新增 `survey_review.py`。
- 新增 `image_generation.py`。
- 增强 Sciverse adapter。
- 保留目标 arXiv parser，只吸收描述/schema。
- 更新 registry。

### Phase 3：图片资产和作者工具

- 新增 `utils/authors.py` 并接入 source/render。
- 新增 `web/assets.py` 或迁到 `render/assets.py`，但测试保持覆盖。
- 新增 `FigureItem/FigureCollection` schema。
- 适配 `FigureAgent` 到目标 artifacts。
- 新增 `run_figures` 和 `figures` stage。

### Phase 4：overview image

- 新增 `OverviewImage` schema。
- 新增/改造 `gpt_image.py`，优先使用 requests 或兼容无 `openai` SDK 的 fail-open 行为。
- 适配 `OverviewImageAgent` prompt 到目标 `VerifiedSurvey/TaxonomyResult/Cards/FigureCollection`。
- 新增 `run_overview` 和 `overview` stage。
- render 插入 overview/figures。

### Phase 5：citation audit 和 bibliography

- 移植 fable5 citation/bibliography 思路。
- 写目标 schema adapters。
- 输出 `citation_audit.json` 和 references 文件。
- 可先不接入默认 `run_all`，或者接在 `verify` 后、`render` 前作为 lightweight audit。

### Phase 6：judge eval

- 移植 `judge_eval.py` 和脚本。
- 增强 artifact loader。
- 新增 markdown report。
- CLI 接 `--judge`, `--no-judge`, `JUDGE_AUTO_EVAL`。
- 补 `tests/test_run_pipeline_judge.py`。

### Phase 7：全量验证

建议分层跑：

```bash
pytest tests/skills/test_registry.py tests/skills/test_sciverse.py tests/skills/test_arxiv.py
pytest tests/skills/test_survey_review.py tests/skills/test_image_generation.py
pytest tests/test_authors.py tests/test_web_assets.py
pytest tests/test_figures_agent.py tests/test_overview_image_agent.py
pytest tests/test_render.py tests/test_pipeline_e2e.py
pytest tests/test_judge_eval.py tests/test_run_pipeline_judge.py
pytest
```

Smoke：

```bash
python run_pipeline.py --topic "World Models" --stage all --offline --inject-false-claim --judge
```

预期输出：

- `plan.json`
- `discovery.json`
- `evidence.jsonl`
- `cards.json`
- `taxonomy.json`
- `figures.json`
- `draft.json`
- `verified.json`
- `overview_image.json`
- `report.html`
- `report.md`
- `judge_report.json`
- `judge_report.md`

## 风险清单

| 风险 | 来源 | 缓解 |
| --- | --- | --- |
| 整包 merge 删除目标核心 pipeline | `fable5/new_skills/judge_eval/overview` | 全部使用手工移植或按文件 cherry-pick 后立即 review |
| 旧 schema 污染目标 schema | `fable5`, `overview` | 只 additive copy 新模型，旧 `SurveyDraft/FinalSurvey/SynthesisOutput` 不复制 |
| 图片路径安全问题 | `figures/overview render` | 统一 `normalize_image_asset_path`，render 前过滤 |
| SVG XSS | mock overview / mock figures | `is_safe_svg` 检查，拒绝危险标签和事件属性 |
| live image API 不可用导致 pipeline 失败 | overview/image skill | fail-open，写 skipped/failed metadata |
| arXiv parser 回退 | `new_skills` arXiv 文件较旧 | 保留目标分支 arXiv parser，局部增强描述 |
| judge 调用真实网络影响测试 | `judge_eval` | fake client/session，CLI test monkeypatch |
| citation audit 和 verifier 双重状态冲突 | fable5 citation audit | audit 只补充报告，不改写 verifier status |
| 长期 memory 污染当前 run | fable5 memory | 默认不启用跨 run memory，只做 run-local trail |
| `--stage figures` 触发昂贵 live API | figures | 明确前置 artifact 要求，默认跳过无输入项 |

## Definition of Done

合并完成需满足：

- 目标分支核心 `run_all` 仍能离线通过。
- 现有 artifacts 名称保持兼容。
- 新增 `figures`/`overview` stage 可单独运行，失败不阻塞 `render`。
- `report.html` 和 `report.md` 能显示安全的 overview/selected figures。
- `python run_pipeline.py --topic "World Models" --stage all --source sciverse --judge` 能在有 key 时输出 `judge_report.json` 和 `judge_report.md`。
- `JUDGE_AUTO_EVAL=1` 自动评测，`--no-judge` 能关闭。
- `JUDGE_MODEL=gpt-5.5` 被 judge client 使用。
- 所有新增模块都有 fake-client 单元测试。
- `pytest` 全量通过，或所有未通过项都有明确外部依赖原因。

