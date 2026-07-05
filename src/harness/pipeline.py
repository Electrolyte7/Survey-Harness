from __future__ import annotations

import base64
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from pathlib import PurePosixPath
from typing import Callable, TypeVar

from .agents.card_agent import CardAgent
from .agents.figures import FigureAgent
from .agents.overview_image import generate_overview_image
from .agents.planner import PlannerAgent
from .agents.relevance_agent import RelevanceAgent
from .agents.taxonomy_agent import TaxonomyAgent
from .agents.verifier_agent import VerifierAgent
from .agents.writer_agent import WriterAgent
from .compaction import block_budget, fit_to_budget, rank_evidence
from .config import Settings, load_settings
from .discovery import discover
from .enrichment import enrich_citations
from .evidence import build_evidence_bank
from .llm.intern_s2 import InternS2Client
from .llm.mock import MockLLM
from .llm.pool import InternS2ClientPool
from .ranking import rank_papers
from .render import render_html, render_markdown
from .schemas import (
    Cards,
    Claim,
    Discovery,
    Evidence,
    FigureCollection,
    OverviewImage,
    PlanOutput,
    SurveyDraft,
    SurveySection,
    TaxonomyResult,
    VerifiedSurvey,
)
from .sources import (
    ArxivSource,
    CompositeSource,
    FixtureSource,
    SciverseSource,
    build_paper_source,
)
from .utils.io import ensure_dir, read_json, read_jsonl, write_json, write_jsonl, write_text
from .utils.logger import setup_logger

# Live Sciverse evidence is rate/cost bound, so only the top-N papers get full
# per-paper retrieval; the long tail gets abstract-only. The offline fixture is
# in-memory, so every paper gets full evidence there.
LIVE_FULL_EVIDENCE_PAPERS = 12
# Bounds on write-stage prompt size: a planner LLM can emit an arbitrarily long
# outline (observed: 24 sections vs. the typical 5-8), and a large evidence
# window per section multiplies prompt size on top of that. A smaller window
# also keeps the model's JSON response short, which markedly reduces malformed
# closing-bracket errors seen on long nested output.
WRITER_MAX_SECTIONS = 8
WRITER_EVIDENCE_CAP = 12
_REPORT_IMAGE_MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".svg": "image/svg+xml",
    ".webp": "image/webp",
}

_T = TypeVar("_T")
_R = TypeVar("_R")


def _rolling_summary(sections: list, budget: int | None) -> str:
    """A compact running summary of prior sections' claim sentences, trimmed to a
    small budget — passed to the next section for continuity (rolling synthesis)."""
    sentences = [c.sentence for s in sections for c in s.claims if c.sentence]
    cap = min(budget or 1200, 1200)
    return " ".join(fit_to_budget(sentences, lambda s: s, cap))


class HarnessPipeline:
    def __init__(
        self,
        force_mock: bool = False,
        *,
        offline: bool = False,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.offline = offline
        # --mock (force_mock) implies an offline SOURCE too, so a mock run never
        # unexpectedly hits the live Sciverse API just because a token is set.
        self._source_offline = offline or force_mock
        # Offline/mock runs draw a placeholder overview image (no image API call).
        self._image_force_mock = offline or force_mock
        self._cached_source: (
            FixtureSource | SciverseSource | ArxivSource | CompositeSource | None
        ) = None
        ensure_dir(self.settings.output_dir)
        ensure_dir(self.settings.log_dir)
        self.logger = setup_logger(self.settings.log_dir / "run.log")
        self.llm = self._build_llm(force_mock=force_mock or offline)
        self.planner = PlannerAgent(llm=self.llm, logger=self.logger)

    def _build_llm(self, force_mock: bool):
        if force_mock:
            self.logger.info("Using MockLLM (force_mock/offline).")
            return MockLLM()
        if not self.settings.intern_api_keys:
            self.logger.info("Using MockLLM because INTERN_API_KEY is not set.")
            return MockLLM()
        if len(self.settings.intern_api_keys) == 1:
            self.logger.info("Using InternS2Client (1 key, max_concurrency=%d).", self._max_workers())
            return InternS2Client(settings=self.settings)
        clients = [
            InternS2Client(settings=replace(self.settings, intern_api_key=key))
            for key in self.settings.intern_api_keys
        ]
        self.logger.info(
            "Using InternS2ClientPool with %d keys (max_concurrency=%d).",
            len(clients), self._max_workers(),
        )
        return InternS2ClientPool(clients)

    def _p(self, name: str):
        return self.settings.output_dir / name

    def _max_workers(self) -> int:
        return max(1, self.settings.intern_max_concurrency)

    def _block_budget(self) -> int | None:
        """Per-prompt dynamic-block token budget, or None when compaction is off.
        Dormant below budget: stages only rank-trim / map-reduce once a block
        would exceed this, so behavior at today's scale is unchanged."""
        if not self.settings.compaction_enabled:
            return None
        return block_budget(self.settings.llm_prompt_budget_tokens)

    def _parallel_map(self, fn: Callable[[_T], _R], items: list[_T]) -> list[_R]:
        """Apply fn to items, concurrently when intern_max_concurrency > 1.

        Preserves input order in the returned list regardless of completion
        order (ThreadPoolExecutor.map guarantees this), so callers can treat
        this as a drop-in replacement for a sequential list comprehension.
        """
        workers = self._max_workers()
        if workers <= 1 or len(items) <= 1:
            return [fn(item) for item in items]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(fn, items))

    def _source(self):
        if self._cached_source is None:
            self._cached_source = build_paper_source(
                self.settings, offline=self._source_offline, logger=self.logger
            )
            self.logger.info("Paper source: %s", type(self._cached_source).__name__)
        return self._cached_source

    # ------------------------------------------------------------------ plan
    def run_plan(self, topic: str) -> PlanOutput:
        self.logger.info("Stage plan: %s", topic)
        plan = self.planner.plan(topic=topic)
        write_json(self._p("plan.json"), plan.model_dump())
        return plan

    # -------------------------------------------------------------- discover
    def run_discover(self, topic: str, plan: PlanOutput | None = None) -> Discovery:
        plan = plan or self._load_plan(topic)
        self.logger.info("Stage discover: %s", topic)
        source = self._source()
        use_fixture_source = isinstance(source, FixtureSource)
        target = self.settings.discover_max_papers
        topic_str = plan.topic or topic

        # 1. Retrieve a wide candidate pool (search + dedupe).
        pool = discover(
            topic=topic_str,
            queries=plan.search_queries,
            source=source,
            max_papers=target * 2,
            logger=self.logger,
        ).papers

        # 2. Drop off-topic papers (no cap yet — rank the whole relevant set).
        relevant = RelevanceAgent(llm=self.llm, logger=self.logger).filter(
            topic_str, pool, max_keep=len(pool), budget=self._block_budget()
        )

        # 3. Quality signal: real citation counts (live sources only; fail-open).
        if not use_fixture_source:
            enrich_citations(relevant, settings=self.settings, logger=self.logger)

        # 4. Two-track quality+recency ranking -> final top-N.
        ranked = rank_papers(relevant, settings=self.settings, top_n=target, logger=self.logger)

        discovery = Discovery(topic=topic_str, papers=ranked)
        write_json(self._p("discovery.json"), discovery.model_dump())
        return discovery

    # ----------------------------------------------------------------- cards
    def run_cards(
        self, topic: str, discovery: Discovery | None = None
    ) -> tuple[Cards, list[Evidence]]:
        discovery = discovery or self._load_discovery()
        self.logger.info("Stage cards: %d papers", len(discovery.papers))
        source = self._source()
        use_fixture_source = isinstance(source, FixtureSource)
        max_full = (
            len(discovery.papers)
            if use_fixture_source
            else min(len(discovery.papers), LIVE_FULL_EVIDENCE_PAPERS)
        )
        evidences = build_evidence_bank(
            discovery, source, self.settings.evidence_top_k, max_full, self.logger
        )
        write_jsonl(self._p("evidence.jsonl"), [e.model_dump() for e in evidences])

        by_paper: dict[str, list[Evidence]] = {}
        for e in evidences:
            by_paper.setdefault(e.paper_id, []).append(e)
        agent = CardAgent(llm=self.llm, logger=self.logger)
        budget = self._block_budget()
        card_list = self._parallel_map(
            lambda p: agent.build_card(p, by_paper.get(p.paper_id, []), budget=budget),
            discovery.papers,
        )
        cards = Cards(topic=discovery.topic, cards=card_list)
        write_json(self._p("cards.json"), cards.model_dump())
        return cards, evidences

    # -------------------------------------------------------------- taxonomy
    def run_taxonomy(self, topic: str, cards: Cards | None = None) -> TaxonomyResult:
        cards = cards or self._load_cards()
        self.logger.info("Stage taxonomy: %d cards", len(cards.cards))
        taxonomy = TaxonomyAgent(llm=self.llm, logger=self.logger).build(
            cards, budget=self._block_budget()
        )
        write_json(self._p("taxonomy.json"), taxonomy.model_dump())
        return taxonomy

    # --------------------------------------------------------------- figures
    def run_figures(
        self,
        topic: str,
        *,
        discovery: Discovery | None = None,
        cards: Cards | None = None,
        taxonomy: TaxonomyResult | None = None,
    ) -> FigureCollection:
        discovery = discovery or self._load_discovery()
        cards = cards or self._load_cards()
        taxonomy = taxonomy or self._load_taxonomy()
        self.logger.info("Stage figures")
        try:
            figures = FigureAgent(
                output_dir=self.settings.output_dir,
                force_mock=self._image_force_mock,
                logger=self.logger,
                max_papers=self.settings.figure_max_papers,
            ).extract_and_select(topic, discovery, cards, taxonomy)
        except Exception as exc:  # never break the pipeline on figure extraction
            self.logger.warning("Figures stage failed; continuing without figures: %s", exc)
            figures = FigureCollection(topic=topic)
        write_json(self._p("figures.json"), figures.model_dump())
        return figures

    # ----------------------------------------------------------------- write
    def run_write(
        self,
        topic: str,
        *,
        plan: PlanOutput | None = None,
        evidences: list[Evidence] | None = None,
        inject_false_claim: bool = False,
    ) -> SurveyDraft:
        plan = plan or self._load_plan(topic)
        evidences = evidences if evidences is not None else self._load_evidence()
        outline = plan.outline or ["Introduction", "Methods", "Discussion"]
        if len(outline) > WRITER_MAX_SECTIONS:
            self.logger.warning(
                "Plan outline has %d sections; capping to %d to bound write-stage cost.",
                len(outline), WRITER_MAX_SECTIONS,
            )
            outline = outline[:WRITER_MAX_SECTIONS]
        self.logger.info("Stage write: %d sections", len(outline))

        compact = self.settings.compaction_enabled
        top_k = self.settings.writer_evidence_top_k
        budget = self._block_budget()
        if compact:
            self.logger.info(
                "Write: per-section evidence selection on (top_k=%d, block_budget=%s tokens%s).",
                top_k, budget,
                ", rolling-synthesis" if self.settings.writer_rolling_synthesis else "",
            )
        writer = WriterAgent(llm=self.llm, logger=self.logger, lang=self.settings.survey_lang)

        def section_evidence(title: str) -> list[Evidence]:
            # Give each section its OWN most-relevant evidence (fixes the old
            # "same first-N rows for every section" gap); render-time budget trims.
            if compact:
                return rank_evidence(evidences, title, top_k=top_k)
            return evidences[:WRITER_EVIDENCE_CAP]

        if compact and self.settings.writer_rolling_synthesis:
            # Sequential: each section sees a compact summary of prior sections.
            sections = []
            prior = ""
            for i, title in enumerate(outline):
                sections.append(
                    writer.write_section(f"s{i}", title, section_evidence(title), budget=budget, prior_summary=prior)
                )
                prior = _rolling_summary(sections, budget)
        else:
            sections = self._parallel_map(
                lambda item: writer.write_section(
                    f"s{item[0]}", item[1], section_evidence(item[1]), budget=budget
                ),
                list(enumerate(outline)),
            )
        if inject_false_claim:
            sections.append(self._false_claim_section(evidences))

        draft = SurveyDraft(
            topic=plan.topic or topic,
            title=f"{plan.topic or topic}: An Evidence-Grounded Survey",
            subtitle="Auto-generated with claim-level citation verification.",
            sections=sections,
        )
        write_json(self._p("draft.json"), draft.model_dump())
        return draft

    def _false_claim_section(self, evidences: list[Evidence]) -> SurveySection:
        """Plant a deliberately unsupported sentence that cites a REAL evidence id
        whose content does not back it — so the verifier is seen catching it."""
        sora = next((e for e in evidences if "sora" in e.paper_id.lower()), None)
        if sora is not None:
            sentence = (
                "Sora is explicitly trained on labeled robot action trajectories to "
                "enable closed-loop robotic control."
            )
            cite = sora.evidence_id
        else:
            target = evidences[0] if evidences else None
            sentence = (
                "This method achieves state-of-the-art results on every benchmark and "
                "has been formally proven to have no limitations."
            )
            cite = target.evidence_id if target else ""
        claim = Claim(
            claim_id="injected-false",
            section_id="demo",
            sentence=sentence,
            claim_type="result",
            citations=[cite] if cite else [],
        )
        return SurveySection(section_id="demo", title="Demo: Injected Claim", claims=[claim])

    # ---------------------------------------------------------------- verify
    def run_verify(
        self,
        topic: str,
        *,
        draft: SurveyDraft | None = None,
        evidences: list[Evidence] | None = None,
    ) -> VerifiedSurvey:
        draft = draft or self._load_draft()
        evidences = evidences if evidences is not None else self._load_evidence()
        self.logger.info("Stage verify")
        verified = VerifierAgent(
            llm=self.llm, logger=self.logger, max_workers=self._max_workers()
        ).verify(draft, evidences)
        write_json(self._p("verified.json"), verified.model_dump())
        return verified

    # ------------------------------------------------------- overview image
    def run_overview(
        self,
        topic: str,
        *,
        taxonomy: TaxonomyResult | None = None,
        cards: Cards | None = None,
    ) -> OverviewImage:
        taxonomy = taxonomy or self._load_taxonomy()
        cards = cards or self._load_cards()
        self.logger.info("Stage overview image")
        overview = generate_overview_image(
            topic, taxonomy, cards,
            settings=self.settings, output_dir=self.settings.output_dir,
            force_mock=self._image_force_mock, logger=self.logger,
        )
        write_json(self._p("overview_image.json"), overview.model_dump())
        return overview

    def _overview_data_uri(self, overview: OverviewImage | None) -> str | None:
        """Read the overview image off disk and inline it as a base64 data URI so
        the report stays self-contained (and PDF-exportable)."""
        if overview is None or not overview.image_path:
            return None
        path = _resolve_report_image_asset(self.settings.output_dir, overview.image_path)
        if path is None:
            return None
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        mime = overview.mime_type or _media_type_for_path(path)
        return f"data:{mime};base64,{b64}"

    def _figure_data_uris(self, figures: FigureCollection | None) -> dict[str, str]:
        if figures is None:
            return {}
        uris: dict[str, str] = {}
        for figure in figures.figures:
            if not figure.image_path:
                continue
            path = _resolve_report_image_asset(self.settings.output_dir, figure.image_path)
            if path is None:
                continue
            b64 = base64.b64encode(path.read_bytes()).decode("ascii")
            uris[figure.figure_id] = f"data:{_media_type_for_path(path)};base64,{b64}"
        return uris

    # ---------------------------------------------------------------- render
    def run_render(
        self,
        topic: str,
        *,
        discovery: Discovery | None = None,
        cards: Cards | None = None,
        taxonomy: TaxonomyResult | None = None,
        verified: VerifiedSurvey | None = None,
        evidences: list[Evidence] | None = None,
        figures: FigureCollection | None = None,
        overview: OverviewImage | None = None,
    ) -> dict[str, str]:
        discovery = discovery or self._load_discovery()
        cards = cards or self._load_cards()
        taxonomy = taxonomy or self._load_taxonomy()
        verified = verified or self._load_verified()
        evidences = evidences if evidences is not None else self._load_evidence()
        if figures is None:
            figures = self._load_figures_optional()
        if overview is None:
            overview = self._load_overview_optional()
        self.logger.info("Stage render")

        title = verified.draft.title or f"{topic}: An Evidence-Grounded Survey"
        subtitle = verified.draft.subtitle
        html = render_html(
            title=title, subtitle=subtitle, discovery=discovery, cards=cards,
            taxonomy=taxonomy, verified=verified, evidences=evidences,
            figures=figures, figure_data_uris=self._figure_data_uris(figures),
            overview_data_uri=self._overview_data_uri(overview),
            overview_caption=overview.caption if overview else "",
        )
        md = render_markdown(
            title=title, subtitle=subtitle, cards=cards,
            taxonomy=taxonomy, verified=verified, evidences=evidences,
            figures=figures, overview=overview,
        )
        html_path = self._p("report.html")
        md_path = self._p("report.md")
        write_text(html_path, html)
        write_text(md_path, md)
        self.logger.info("Wrote %s and %s", html_path, md_path)
        return {"html": str(html_path), "markdown": str(md_path)}

    # ------------------------------------------------------------------- all
    def run_all(self, topic: str, inject_false_claim: bool = False) -> dict[str, str]:
        plan = self.run_plan(topic)
        discovery = self.run_discover(topic, plan=plan)
        cards, evidences = self.run_cards(topic, discovery=discovery)
        taxonomy = self.run_taxonomy(topic, cards=cards)
        figures = self.run_figures(topic, discovery=discovery, cards=cards, taxonomy=taxonomy)
        overview = self.run_overview(topic, taxonomy=taxonomy, cards=cards)
        draft = self.run_write(
            topic, plan=plan, evidences=evidences, inject_false_claim=inject_false_claim
        )
        verified = self.run_verify(topic, draft=draft, evidences=evidences)
        paths = self.run_render(
            topic, discovery=discovery, cards=cards, taxonomy=taxonomy,
            verified=verified, evidences=evidences, figures=figures, overview=overview,
        )
        self.logger.info("Pipeline complete: %s", paths)
        return paths

    # --------------------------------------------------------------- loaders
    def _load_plan(self, topic: str) -> PlanOutput:
        path = self._p("plan.json")
        if not path.exists():
            self.logger.info("plan.json missing; running plan stage.")
            return self.run_plan(topic)
        return PlanOutput.model_validate(read_json(path))

    def _load_discovery(self) -> Discovery:
        return Discovery.model_validate(read_json(self._require("discovery.json", "discover")))

    def _load_cards(self) -> Cards:
        return Cards.model_validate(read_json(self._require("cards.json", "cards")))

    def _load_taxonomy(self) -> TaxonomyResult:
        return TaxonomyResult.model_validate(read_json(self._require("taxonomy.json", "taxonomy")))

    def _load_draft(self) -> SurveyDraft:
        return SurveyDraft.model_validate(read_json(self._require("draft.json", "write")))

    def _load_verified(self) -> VerifiedSurvey:
        return VerifiedSurvey.model_validate(read_json(self._require("verified.json", "verify")))

    def _load_evidence(self) -> list[Evidence]:
        return [Evidence.model_validate(row) for row in read_jsonl(self._require("evidence.jsonl", "cards"))]

    def _load_overview_optional(self) -> OverviewImage | None:
        """Overview image is optional — render works fine without it."""
        path = self._p("overview_image.json")
        if not path.exists():
            return None
        return OverviewImage.model_validate(read_json(path))

    def _load_figures_optional(self) -> FigureCollection | None:
        path = self._p("figures.json")
        if not path.exists():
            return None
        return FigureCollection.model_validate(read_json(path))

    def _require(self, name: str, stage: str):
        path = self._p(name)
        if not path.exists():
            raise FileNotFoundError(
                f"{name} not found in {self.settings.output_dir}. Run `--stage {stage}` first "
                f"(or `--stage all`)."
            )
        return path


def _resolve_report_image_asset(output_dir: Path, asset_path: str) -> Path | None:
    if not asset_path or "\x00" in asset_path or "\\" in asset_path or "://" in asset_path:
        return None
    pure = PurePosixPath(asset_path)
    if pure.is_absolute() or any(part in {"", ".", ".."} for part in pure.parts):
        return None
    if len(pure.parts) < 2 or pure.parts[0] not in {"figures", "overview"}:
        return None
    if pure.suffix.casefold() not in _REPORT_IMAGE_MEDIA_TYPES:
        return None
    root = (Path(output_dir) / pure.parts[0]).resolve()
    candidate = (Path(output_dir) / Path(*pure.parts)).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        return None
    if not candidate.exists() or not candidate.is_file():
        return None
    if candidate.suffix.casefold() == ".svg":
        try:
            text = candidate.read_text(encoding="utf-8", errors="ignore")[:200_000]
        except OSError:
            return None
        if re.search(r"<\s*script\b|<\s*foreignObject\b|\son[a-z]+\s*=|javascript\s*:|data\s*:\s*text/html", text, re.I):
            return None
    return candidate


def _media_type_for_path(path: Path) -> str:
    return _REPORT_IMAGE_MEDIA_TYPES.get(path.suffix.casefold(), "application/octet-stream")
