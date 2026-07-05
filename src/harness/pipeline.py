from __future__ import annotations

import json
from collections import Counter
import re
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .agent_loop import AgentLoop
from .agent_orchestrator import BoundedReviewOrchestrator
from .agents.planner import PlannerAgent, extract_json
from .artifacts import RunArtifacts
from .audit_citations import audit_citations
from .bibliography import export_bibliography_files, render_author_year_bibliography
from .citations import build_citation_bundle, build_citation_mentions, format_paragraph_citation
from .config import Settings, load_settings
from .memory import SurveyMemoryStore
from .llm.intern_s2 import InternS2Client, InternS2ConfigError
from .llm.mock import MockLLM
from .schemas import (
    AuditFinding,
    Claim,
    CitationMention,
    CitationRecord,
    DraftParagraph,
    EvidenceCard,
    PlanOutput,
    RetrievalResult,
    SearchHit,
    SectionDraft,
    SectionPlan,
    SkillManifest,
    SurveyDraft,
    SurveyRunManifest,
    SurveyRunResult,
)
from .skills.adapters.image_generation import ResearchImageClient
from .skills.context import build_skill_context
from .skills.manager import SkillManager
from .skills.registry import build_default_skill_manager, build_research_image_tools
from .utils.io import ensure_dir, write_json
from .utils.logger import setup_logger


class HarnessPipeline:
    def __init__(
        self,
        force_mock: bool = False,
        settings: Settings | None = None,
        llm: Any | None = None,
        skill_manager: SkillManager | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        ensure_dir(self.settings.output_dir)
        ensure_dir(self.settings.log_dir)
        self.logger = setup_logger(self.settings.log_dir / "run.log")
        self.force_mock = force_mock
        self.llm = llm or self._build_llm(force_mock=force_mock)
        self.skill_manager = skill_manager or build_default_skill_manager()
        self.planner = PlannerAgent(llm=self.llm, logger=self.logger)
        self.memory_enabled = self.settings.enable_memory

    def _build_llm(self, force_mock: bool):
        if force_mock:
            if not self.settings.allow_mock_fallback:
                raise InternS2ConfigError("Mock fallback is disabled in real-API mode.")
            self.logger.info("Using MockLLM because --mock was provided.")
            return MockLLM()
        if not self.settings.intern_api_key:
            if self.settings.allow_mock_fallback:
                self.logger.info("Using MockLLM because INTERN_API_KEY is not set.")
                return MockLLM()
            raise InternS2ConfigError("INTERN_API_KEY or INTERN_S2_API_KEY is required in real-API mode.")
        self.logger.info("Using InternS2Client.")
        return InternS2Client(settings=self.settings)

    def run_plan(self, topic: str) -> PlanOutput:
        self.logger.info("Starting plan stage for topic: %s", topic)
        plan = self.planner.plan(topic=topic, max_retries=self.settings.plan_max_retries, extra_context=None)
        output_path = self.settings.output_dir / "plan.json"
        write_json(output_path, plan.model_dump())
        self.logger.info("Saved plan output to %s", output_path)
        return plan

    def run_survey(self, topic: str, include_research_figure: bool | None = None, include_review_loop: bool | None = None) -> SurveyRunResult:
        self.logger.info("Starting survey stage for topic: %s", topic)
        plan = self.planner.plan(topic=topic, max_retries=self.settings.plan_max_retries, extra_context=None)
        run_id = self._build_run_id(plan.normalized_topic or plan.topic)
        run_dir = self.settings.output_dir / run_id
        artifacts = RunArtifacts(run_dir)
        memory_store = SurveyMemoryStore(self.settings.memory_dir / run_id, top_k=self.settings.memory_top_k) if self.memory_enabled else None
        memory_hits: list[dict[str, Any]] = []

        retrieval_results = self._retrieve_results(plan, artifacts)
        evidence_cards = self._build_evidence_cards(plan, retrieval_results)
        evidence_cards = self._maybe_enrich_with_mineru(evidence_cards)
        section_plans = self._build_section_plans(plan, evidence_cards)

        figure_enabled = self.settings.enable_research_figures if include_research_figure is None else include_research_figure
        if figure_enabled:
            self._register_research_image_skill(run_dir)

        section_drafts: list[SectionDraft] = []
        audit_findings: list[AuditFinding] = []
        for section_plan in section_plans:
            if self._is_methodology_section(section_plan.title):
                draft = self._build_methodology_section(section_plan, plan, retrieval_results, evidence_cards)
            elif self._is_conclusion_section(section_plan.title):
                draft = self._build_conclusion_section(section_plan, plan, section_drafts, evidence_cards)
            else:
                draft = self._draft_section(
                    section_plan,
                    evidence_cards,
                    enable_research_figures=figure_enabled,
                )
            findings = self._audit_section(section_plan, draft, evidence_cards)
            if self._needs_repair(findings):
                draft = self._repair_section(section_plan, draft, evidence_cards, findings)
                findings = self._audit_section(section_plan, draft, evidence_cards)
            section_drafts.append(draft)
            audit_findings.extend(findings)

        section_drafts = [
            draft.model_copy(
                update={"figure_paths": [self._relative_run_path(run_dir, path) for path in draft.figure_paths]}
            )
            for draft in section_drafts
        ]

        citation_records, evidence_to_citation_id = build_citation_bundle(evidence_cards)
        citation_mentions = build_citation_mentions(section_drafts, evidence_to_citation_id, citation_records)
        citation_audit_findings = audit_citations(citation_records, citation_mentions, evidence_cards, section_drafts)
        audit_findings.extend(citation_audit_findings)

        memory_payload = None
        if memory_store:
            evidence_memory = memory_store.remember_evidence_bank(run_id=run_id, plan=plan, evidence_cards=evidence_cards)
            paper_memory = memory_store.remember_paper_cards(
                run_id=run_id,
                plan=plan,
                retrieval_results=retrieval_results,
            )
            concept_memory = memory_store.remember_concept_graph(
                run_id=run_id,
                plan=plan,
                section_plans=section_plans,
            )
            section_memory = memory_store.remember_section_trail(
                run_id=run_id,
                plan=plan,
                section_drafts=section_drafts,
                audit_findings=audit_findings,
            )
            memory_hits = memory_store.context_payload(plan.normalized_topic or plan.topic)

        figure_paths = [self._relative_run_path(run_dir, path) for draft in section_drafts for path in draft.figure_paths]
        if figure_enabled and not figure_paths:
            self._register_research_image_skill(run_dir)
            figure_paths = self._maybe_generate_research_figure(run_id, run_dir, plan, section_plans, section_drafts, evidence_cards)

        survey_draft = self._render_survey(
            plan,
            retrieval_results,
            section_plans,
            section_drafts,
            evidence_cards,
            citation_records,
            evidence_to_citation_id,
            audit_findings,
            figure_paths,
        )
        review_enabled = self.settings.enable_review_loop if include_review_loop is None else include_review_loop
        survey_draft, review_payload = self._maybe_refine_survey(
            run_id=run_id,
            plan=plan,
            survey_draft=survey_draft,
            section_drafts=section_drafts,
            evidence_cards=evidence_cards,
            citation_records=citation_records,
            run_dir=run_dir,
            enabled=review_enabled,
        )

        if memory_store:
            section_memory = memory_store.remember_section_trail(
                run_id=run_id,
                plan=plan,
                section_drafts=section_drafts,
                audit_findings=audit_findings,
            )
            survey_memory = memory_store.remember_survey(
                run_id=run_id,
                plan=plan,
                survey_draft=survey_draft,
                section_drafts=section_drafts,
                evidence_cards=evidence_cards,
                citation_records=citation_records,
                context_hits=memory_hits,
            )
            memory_payload = {
                "context_hits": memory_hits,
                "evidence_memory": evidence_memory,
                "paper_memory": paper_memory,
                "concept_memory": concept_memory,
                "section_memory": section_memory,
                "summary": survey_memory,
                "snapshot": memory_store.snapshot(),
                "audit_trail": {
                    "section_ids": [draft.section_id for draft in section_drafts],
                    "finding_count": len(audit_findings),
                    "citation_finding_count": len(citation_audit_findings),
                },
            }

        skill_manifest = self.skill_manager.manifest(run_id=run_id, active_stage="survey")
        artifact_index = self._write_survey_artifacts(
            artifacts=artifacts,
            plan=plan,
            retrieval_results=retrieval_results,
            evidence_cards=evidence_cards,
            citation_records=citation_records,
            citation_mentions=citation_mentions,
            citation_audit_findings=citation_audit_findings,
            section_plans=section_plans,
            section_drafts=section_drafts,
            audit_findings=audit_findings,
            survey_draft=survey_draft,
            skill_manifest=skill_manifest,
            run_id=run_id,
            memory_context=memory_hits,
            memory_payload=memory_payload,
            review_payload=review_payload,
        )

        run_manifest = SurveyRunManifest(
            run_id=run_id,
            topic=plan.topic,
            normalized_topic=plan.normalized_topic or plan.topic,
            mode="survey",
            created_at=datetime.now(timezone.utc).isoformat(),
            output_dir=str(run_dir),
            model=getattr(self.llm, "model", self.settings.intern_model),
            active_stage="survey",
            format_version=self.settings.survey_output_format,
            bibliography_style="author-year",
            memory_enabled=self.settings.enable_memory,
            review_enabled=review_enabled,
            plan=plan,
            artifact_index=artifact_index,
            skill_manifest_path=artifact_index["skills_manifest"],
        )
        artifacts.write_json("run_manifest.json", run_manifest.model_dump())

        result = SurveyRunResult(
            run_manifest=run_manifest,
            retrieval_results=retrieval_results,
            evidence_cards=evidence_cards,
            citation_records=citation_records,
            citation_mentions=citation_mentions,
            citation_audit_findings=citation_audit_findings,
            section_plans=section_plans,
            section_drafts=section_drafts,
            audit_findings=audit_findings,
            draft=survey_draft,
            skill_manifest=skill_manifest,
            artifact_index=artifact_index,
        )
        self.logger.info("Survey run completed in %s", run_dir)
        return result

    def _retrieve_results(self, plan: PlanOutput, artifacts: RunArtifacts) -> list[RetrievalResult]:
        retrieval_results: list[RetrievalResult] = []
        for idx, query in enumerate(plan.search_queries[: self.settings.survey_max_queries]):
            result = self._run_sciverse_query(query, idx)
            retrieval_results.append(result)
        artifacts.write_json("retrieval_results.json", [result.model_dump() for result in retrieval_results])
        return retrieval_results

    def _run_sciverse_query(self, query: str, query_index: int) -> RetrievalResult:
        raw = self.skill_manager.execute(
            "sciverse_semantic_search",
            {
                "query": query,
                "top_k": self.settings.survey_hits_per_query,
                "mode": "balanced",
            },
            stage="retrieve",
        )
        hits = self._normalize_hits(raw, query=query, source="sciverse")
        if not hits:
            raw = self.skill_manager.execute(
                "sciverse_search_papers",
                {
                    "query": query,
                    "page_size": self.settings.survey_hits_per_query,
                },
                stage="retrieve",
            )
            hits = self._normalize_hits(raw, query=query, source="sciverse")
        if not hits:
            if self.settings.allow_mock_fallback:
                hits = self._mock_hits(query=query, query_index=query_index)
            else:
                message = raw.get("message", "retrieval returned no hits") if isinstance(raw, dict) else "retrieval returned no hits"
                raise RuntimeError(f"Sciverse retrieval failed for query '{query}': {message}")
        return RetrievalResult(
            query=query,
            hits=hits,
            selected_source_ids=[hit.source_id for hit in hits[: self.settings.survey_hits_per_query]],
            notes=[] if raw.get("ok", True) else [str(raw.get("message", "retrieval fallback used"))],
        )

    def _maybe_enrich_with_mineru(self, evidence_cards: list[EvidenceCard]) -> list[EvidenceCard]:
        if self.force_mock:
            return evidence_cards

        enriched: list[EvidenceCard] = []
        for card in evidence_cards:
            updated = card.model_copy(deep=True)
            if self._looks_like_parse_candidate(updated.source_url):
                raw = self.skill_manager.execute(
                    "mineru_parse_url",
                    {"url": updated.source_url, "poll": True},
                    stage="parse",
                )
                markdown = raw.get("markdown") if raw.get("ok") else None
                if isinstance(markdown, str) and markdown.strip():
                    updated.source_kind = "mineru"
                    updated.summary = self._summarize_text(markdown, limit=240)
                    updated.quote = self._summarize_text(markdown, limit=360)
                    updated.tags = sorted(set(updated.tags + ["mineru-parsed"]))
            enriched.append(updated)
        return enriched

    def _build_evidence_cards(self, plan: PlanOutput, retrieval_results: list[RetrievalResult]) -> list[EvidenceCard]:
        cards: list[EvidenceCard] = []
        seen_keys: set[str] = set()
        counter = 1
        for retrieval in retrieval_results:
            for hit in retrieval.hits[: self.settings.survey_hits_per_query]:
                key = hit.source_id or hit.url or hit.title
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                quote = hit.snippet.strip() or f"Evidence relevant to {retrieval.query}."
                summary = self._summarize_text(quote, limit=180)
                metadata = hit.metadata if isinstance(hit.metadata, dict) else {}
                card = EvidenceCard(
                    evidence_id=f"E{counter:03d}",
                    source_id=hit.source_id or f"source-{counter:03d}",
                    title=hit.title or retrieval.query,
                    quote=quote,
                    summary=summary,
                    query=retrieval.query,
                    locator=self._build_locator(hit),
                    source_url=hit.url,
                    source_kind=hit.source,
                    confidence=max(0.2, min(1.0, hit.score or 0.5)),
                    authors=hit.authors,
                    year=hit.year,
                    venue=hit.venue,
                    doi=hit.doi,
                    citation_key=hit.citation_key or self._derive_citation_key(hit),
                    tags=self._card_tags(plan, retrieval.query, hit),
                )
                cards.append(card)
                counter += 1
                if len(cards) >= self.settings.survey_max_queries * self.settings.survey_hits_per_query:
                    break
            if len(cards) >= self.settings.survey_max_queries * self.settings.survey_hits_per_query:
                break

        if not cards:
            if self.settings.allow_mock_fallback:
                cards = self._mock_evidence_cards(plan)
            else:
                raise RuntimeError("No evidence cards were produced from live retrieval.")
        return cards

    def _build_section_plans(self, plan: PlanOutput, evidence_cards: list[EvidenceCard]) -> list[SectionPlan]:
        section_plans: list[SectionPlan] = []
        max_sections = min(len(plan.outline), self.settings.survey_max_sections)
        if max_sections == 0:
            max_sections = 1
        ranked_cards = evidence_cards[:]
        for idx, title in enumerate(plan.outline[:max_sections], start=1):
            purpose = self._section_purpose(title)
            scored = sorted(
                ranked_cards,
                key=lambda card: self._evidence_score(title=title, purpose=purpose, card=card, query_plan=plan.search_queries),
                reverse=True,
            )
            selected = scored[: max(1, min(self.settings.survey_claims_per_section, len(scored)))]
            if not selected:
                selected = ranked_cards[:1]
            section_plans.append(
                SectionPlan(
                    section_id=f"S{idx:02d}",
                    title=title,
                    purpose=purpose,
                    evidence_ids=[card.evidence_id for card in selected],
                    claim_goals=[f"Use {card.title} to support {title}." for card in selected],
                    source_queries=list(plan.search_queries[: self.settings.survey_max_queries]),
                )
            )
        return section_plans

    def _draft_section(
        self,
        section_plan: SectionPlan,
        evidence_cards: list[EvidenceCard],
        enable_research_figures: bool = False,
    ) -> SectionDraft:
        selected_cards = [card for card in evidence_cards if card.evidence_id in section_plan.evidence_ids]
        prompt = self._build_section_prompt(section_plan, selected_cards)
        try:
            loop: AgentLoop | None = None
            if enable_research_figures and hasattr(self.llm, "complete"):
                loop = AgentLoop(self.llm, self.skill_manager, max_tool_rounds=4)
                raw_output = loop.run(
                    user_message=prompt,
                    system_message=(
                        "You are drafting one section of a local academic survey. "
                        "If a publication-style figure would help this section, call generate_research_figure before finishing. "
                        "Return strict JSON only."
                    ),
                    stage="survey",
                    bundle_names=["visualization"],
                    allow_named_tool_fallback=False,
                )
            else:
                raw_output = self.llm.chat(prompt)
            data = extract_json(raw_output)
            draft = SectionDraft.model_validate(self._normalize_section_draft_payload(section_plan, data))
            if loop and loop.last_artifact_paths:
                draft = draft.model_copy(update={"figure_paths": list(loop.last_artifact_paths)})
            if not draft.claims or not draft.paragraphs:
                raise ValueError("Section draft missing claims or paragraphs")
            return draft
        except Exception as exc:
            self.logger.info("Section draft fell back for %s: %s", section_plan.section_id, exc)
            return self._fallback_section_draft(section_plan, selected_cards)

    def _audit_section(
        self,
        section_plan: SectionPlan,
        draft: SectionDraft,
        evidence_cards: list[EvidenceCard],
    ) -> list[AuditFinding]:
        evidence_ids = {card.evidence_id for card in evidence_cards}
        claim_ids = {claim.claim_id for claim in draft.claims}
        findings: list[AuditFinding] = []
        for claim in draft.claims:
            if not claim.evidence_ids:
                findings.append(
                    AuditFinding(
                        section_id=section_plan.section_id,
                        claim_id=claim.claim_id,
                        verdict="unsupported",
                        reason="Claim has no linked evidence ids.",
                        repair_action="prune",
                        severity="high",
                    )
                )
                continue
            missing = [eid for eid in claim.evidence_ids if eid not in evidence_ids]
            if missing:
                findings.append(
                    AuditFinding(
                        section_id=section_plan.section_id,
                        claim_id=claim.claim_id,
                        verdict="mismatch",
                        reason=f"Unknown evidence ids: {', '.join(missing)}",
                        repair_action="prune",
                        severity="high",
                    )
                )
            else:
                findings.append(
                    AuditFinding(
                        section_id=section_plan.section_id,
                        claim_id=claim.claim_id,
                        verdict="supported",
                        reason="Evidence ids are present in the run evidence set.",
                        repair_action="keep",
                        severity="info",
                    )
                )
        for paragraph in draft.paragraphs:
            unknown = [claim_id for claim_id in paragraph.claim_ids if claim_id not in claim_ids]
            if unknown:
                findings.append(
                    AuditFinding(
                        section_id=section_plan.section_id,
                        claim_id=paragraph.paragraph_id,
                        verdict="mismatch",
                        reason=f"Paragraph references unknown claims: {', '.join(unknown)}",
                        repair_action="prune",
                        severity="medium",
                    )
                )
        return findings

    def _needs_repair(self, findings: list[AuditFinding]) -> bool:
        return any(f.verdict != "supported" for f in findings)

    def _repair_section(
        self,
        section_plan: SectionPlan,
        draft: SectionDraft,
        evidence_cards: list[EvidenceCard],
        findings: list[AuditFinding],
    ) -> SectionDraft:
        valid_evidence_ids = {card.evidence_id for card in evidence_cards}
        supported_claims = [
            claim
            for claim in draft.claims
            if claim.evidence_ids and all(evidence_id in valid_evidence_ids for evidence_id in claim.evidence_ids)
        ]
        if not supported_claims:
            fallback_cards = [card for card in evidence_cards if card.evidence_id in section_plan.evidence_ids]
            return self._fallback_section_draft(section_plan, fallback_cards or evidence_cards)

        repaired_paragraphs: list[DraftParagraph] = []
        chunk_size = max(1, self.settings.survey_paragraphs_per_section)
        for index in range(0, len(supported_claims), chunk_size):
            chunk = supported_claims[index : index + chunk_size]
            text = " ".join(self._claim_to_sentence(claim, evidence_cards) for claim in chunk)
            repaired_paragraphs.append(
                DraftParagraph(
                    paragraph_id=f"{section_plan.section_id}.p{len(repaired_paragraphs) + 1}",
                    text=text,
                    claim_ids=[claim.claim_id for claim in chunk],
                )
            )

        return SectionDraft(
            section_id=section_plan.section_id,
            title=section_plan.title,
            summary=f"Revised after audit to keep only evidence-backed claims for {section_plan.title}.",
            claims=supported_claims,
            paragraphs=repaired_paragraphs,
            evidence_ids=section_plan.evidence_ids,
            status="revised",
        )
    def _build_section_prompt(self, section_plan: SectionPlan, evidence_cards: list[EvidenceCard]) -> str:
        evidence_payload = json.dumps([card.model_dump() for card in evidence_cards], ensure_ascii=False, indent=2)
        active_context = build_skill_context(
            self.skill_manager,
            "survey",
            task_text=f"{section_plan.title} {section_plan.purpose}",
            context_chars=len(evidence_payload),
            max_bundles=3,
        )
        return f"""SURVEY_STAGE: draft_section
You are drafting one section of a local academic survey.
Use only the evidence cards provided below.
Return strict JSON only. Do not add prose outside JSON.
If a publication-style figure would improve the section, call generate_research_figure and place any returned artifact paths into figure_paths.

Active tools: {", ".join(active_context["active_tools"]) or "none"}
SECTION_ID: {section_plan.section_id}
SECTION_TITLE: {section_plan.title}
SECTION_PURPOSE: {section_plan.purpose}
ALLOWED_EVIDENCE_IDS: {", ".join(section_plan.evidence_ids)}
MAX_PARAGRAPHS: {self.settings.survey_paragraphs_per_section}
MAX_CLAIMS: {self.settings.survey_claims_per_section}

EVIDENCE_CARDS_JSON:
{evidence_payload}

Required JSON shape:
{{
  "section_id": "...",
  "title": "...",
  "summary": "...",
  "claims": [
    {{"claim_id": "...", "text": "...", "evidence_ids": ["E001"], "confidence": 0.8}}
  ],
  "paragraphs": [
    {{"paragraph_id": "...", "text": "...", "claim_ids": ["..."]}}
  ],
  "figure_paths": ["relative/or/absolute/path.png"]
}}
"""

    def _normalize_section_draft_payload(self, section_plan: SectionPlan, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("Section draft payload must be an object")
        payload.setdefault("section_id", section_plan.section_id)
        payload.setdefault("title", section_plan.title)
        payload.setdefault("summary", section_plan.purpose)
        payload.setdefault("claims", [])
        payload.setdefault("paragraphs", [])
        payload.setdefault("figure_paths", [])
        payload.setdefault("evidence_ids", section_plan.evidence_ids)
        payload.setdefault("status", "draft")
        return payload

    def _fallback_section_draft(self, section_plan: SectionPlan, evidence_cards: list[EvidenceCard]) -> SectionDraft:
        selected_cards = evidence_cards[: max(1, min(len(evidence_cards), self.settings.survey_claims_per_section))]
        if not selected_cards:
            selected_cards = [
                EvidenceCard(
                    evidence_id=f"{section_plan.section_id}.E1",
                    source_id=f"mock-{section_plan.section_id}",
                    title=section_plan.title,
                    quote=section_plan.purpose,
                    summary=section_plan.purpose,
                    source_kind="mock",
                )
            ]

        claims: list[Claim] = []
        for idx, card in enumerate(selected_cards, start=1):
            claims.append(
                Claim(
                    claim_id=f"{section_plan.section_id}.c{idx}",
                    text=self._claim_text_from_card(section_plan, card),
                    evidence_ids=[card.evidence_id],
                    confidence=card.confidence,
                )
            )

        paragraphs: list[DraftParagraph] = []
        chunk_size = max(1, self.settings.survey_paragraphs_per_section)
        for index in range(0, len(claims), chunk_size):
            chunk = claims[index : index + chunk_size]
            paragraphs.append(
                DraftParagraph(
                    paragraph_id=f"{section_plan.section_id}.p{len(paragraphs) + 1}",
                    text=" ".join(self._claim_to_sentence(claim, evidence_cards) for claim in chunk),
                    claim_ids=[claim.claim_id for claim in chunk],
                )
            )

        return SectionDraft(
            section_id=section_plan.section_id,
            title=section_plan.title,
            summary=f"{section_plan.title} synthesizes {len(selected_cards)} evidence cards around {section_plan.purpose.lower()}.",
            claims=claims,
            paragraphs=paragraphs,
            evidence_ids=section_plan.evidence_ids,
            figure_paths=[],
            status="draft",
        )

    def _claim_text_from_card(self, section_plan: SectionPlan, card: EvidenceCard) -> str:
        base = card.summary.strip() or self._summarize_text(card.quote, limit=140)
        if not base:
            base = f"{card.title} supports the section {section_plan.title}."
        if not base.endswith("."):
            base += "."
        return base

    def _claim_to_sentence(self, claim: Claim, evidence_cards: list[EvidenceCard]) -> str:
        prefix = claim.text.strip()
        if not prefix.endswith((".", "!", "?")):
            prefix += "."
        return prefix

    def _citation_suffix(
        self,
        paragraph: DraftParagraph,
        draft: SectionDraft,
        evidence_to_citation_id: dict[str, str],
        citation_records: list[CitationRecord],
    ) -> str:
        claim_map = {claim.claim_id: claim for claim in draft.claims}
        evidence_ids: list[str] = []
        for claim_id in paragraph.claim_ids:
            claim = claim_map.get(claim_id)
            if claim:
                evidence_ids.extend(claim.evidence_ids)
        suffix = format_paragraph_citation(evidence_ids, evidence_to_citation_id, citation_records)
        return suffix

    def _render_survey(
        self,
        plan: PlanOutput,
        retrieval_results: list[RetrievalResult],
        section_plans: list[SectionPlan],
        section_drafts: list[SectionDraft],
        evidence_cards: list[EvidenceCard],
        citation_records: list[CitationRecord],
        evidence_to_citation_id: dict[str, str],
        audit_findings: list[AuditFinding],
        figure_paths: list[str],
    ) -> SurveyDraft:
        draft_lookup = {draft.section_id: draft for draft in section_drafts}
        abstract = self._compose_abstract(plan, retrieval_results, evidence_cards, section_drafts)
        keywords = self._compose_keywords(plan, section_plans)

        lines: list[str] = [f"# {plan.normalized_topic or plan.topic}", ""]
        lines.append("## Abstract")
        lines.append("")
        lines.append(abstract)
        lines.append("")
        lines.append("## Keywords")
        lines.append("")
        lines.append(", ".join(keywords))
        lines.append("")

        for index, section_plan in enumerate(section_plans, start=1):
            draft = draft_lookup[section_plan.section_id]
            lines.append(f"## {index}. {draft.title}")
            lines.append("")
            if draft.summary:
                lines.append(draft.summary)
                lines.append("")
            for paragraph in draft.paragraphs:
                citation_suffix = self._citation_suffix(paragraph, draft, evidence_to_citation_id, citation_records)
                lines.append(f"{paragraph.text}{citation_suffix}")
                lines.append("")
            section_figure_paths = draft.figure_paths or (
                figure_paths if figure_paths and self._is_methodology_section(draft.title) else []
            )
            if section_figure_paths:
                lines.extend(self._render_figure_block(section_figure_paths, draft.title))

        lines.append("## References")
        lines.append("")
        for reference_line in render_author_year_bibliography(citation_records):
            lines.append(reference_line)
        lines.append("")

        lines.append("### Evidence Appendix")
        lines.append("")
        for card in evidence_cards:
            locator = f" · {card.locator}" if card.locator else ""
            source_url = f" · {card.source_url}" if card.source_url else ""
            lines.append(f"- **{card.evidence_id}** {card.title}{locator}{source_url}")
            lines.append(f"  - {card.quote}")
        lines.append("")

        lines.append("## Audit Summary")
        lines.append("")
        audit_counts = Counter(finding.verdict for finding in audit_findings)
        for key in ["supported", "mismatch", "unsupported"]:
            lines.append(f"- {key}: {audit_counts.get(key, 0)}")

        markdown = "\n".join(lines).rstrip() + "\n"
        section_titles = [draft.title for draft in section_drafts]
        return SurveyDraft(
            title=plan.normalized_topic or plan.topic,
            markdown=markdown,
            section_titles=section_titles,
            abstract=abstract,
            keywords=keywords,
            figure_paths=figure_paths,
            format_version=self.settings.survey_output_format,
            citation_style="author-year",
            bibliography_count=len(citation_records),
            audit_summary={key: audit_counts.get(key, 0) for key in ["supported", "mismatch", "unsupported"]},
            word_count=len(markdown.split()),
        )

    def _write_survey_artifacts(
        self,
        artifacts: RunArtifacts,
        plan: PlanOutput,
        retrieval_results: list[RetrievalResult],
        evidence_cards: list[EvidenceCard],
        citation_records: list[CitationRecord],
        citation_mentions: list[CitationMention],
        citation_audit_findings: list[AuditFinding],
        section_plans: list[SectionPlan],
        section_drafts: list[SectionDraft],
        audit_findings: list[AuditFinding],
        survey_draft: SurveyDraft,
        skill_manifest: SkillManifest,
        run_id: str,
        memory_context: list[dict[str, Any]] | None = None,
        memory_payload: dict[str, Any] | None = None,
        review_payload: dict[str, Any] | None = None,
    ) -> dict[str, str]:
        artifact_index = {
            "plan": "plan.json",
            "retrieval_results": "retrieval_results.json",
            "evidence_cards": "evidence_cards.json",
            "citation_records": "references.json",
            "citation_mentions": "citation-map.json",
            "citation_audit_findings": "citation_audit_findings.json",
            "citation_resolver": "citation-resolver.json",
            "references_bib": "references.bib",
            "references_csl": "references.csl.json",
            "section_plans": "section_plans.json",
            "section_drafts": "section_drafts.json",
            "audit_findings": "audit_findings.json",
            "survey": "survey.md",
            "survey_summary": "survey_summary.json",
            "skills_manifest": "skills_manifest.json",
            "run_manifest": "run_manifest.json",
            "memory_context": "memory_context.json",
            "memory_snapshot": "memory_snapshot.json",
            "memory_summary": "memory_summary.json",
            "evidence_memory": "evidence_memory.json",
            "paper_memory": "paper_memory.json",
            "concept_memory": "concept_memory.json",
            "section_memory": "section_memory.json",
            "audit_trail": "audit_trail.json",
            "review_transcript": "review_transcript.json",
        }
        artifacts.write_json(artifact_index["plan"], plan.model_dump())
        artifacts.write_json(artifact_index["retrieval_results"], [result.model_dump() for result in retrieval_results])
        artifacts.write_json(artifact_index["evidence_cards"], [card.model_dump() for card in evidence_cards])
        artifacts.write_json(artifact_index["citation_records"], [record.model_dump() for record in citation_records])
        artifacts.write_json(artifact_index["citation_mentions"], [mention.model_dump() for mention in citation_mentions])
        artifacts.write_json(artifact_index["citation_audit_findings"], [finding.model_dump() for finding in citation_audit_findings])
        citation_export_index = export_bibliography_files(artifacts.root, citation_records)
        artifact_index.update(citation_export_index)
        artifacts.write_json(artifact_index["citation_resolver"], {
            "record_count": len(citation_records),
            "mention_count": len(citation_mentions),
            "resolver_version": "citation-v1",
        })
        artifacts.write_json(artifact_index["section_plans"], [section.model_dump() for section in section_plans])
        artifacts.write_json(artifact_index["section_drafts"], [draft.model_dump() for draft in section_drafts])
        artifacts.write_json(artifact_index["audit_findings"], [finding.model_dump() for finding in audit_findings])
        artifacts.write_markdown(artifact_index["survey"], survey_draft.markdown)
        artifacts.write_json(artifact_index["survey_summary"], survey_draft.model_dump())
        artifacts.write_json(artifact_index["skills_manifest"], skill_manifest.model_dump())
        if memory_payload is not None:
            artifacts.write_json(artifact_index["memory_context"], memory_payload.get("context_hits", []))
            artifacts.write_json(artifact_index["memory_snapshot"], memory_payload.get("snapshot", {}))
            artifacts.write_json(artifact_index["memory_summary"], memory_payload.get("summary", {}))
            artifacts.write_json(artifact_index["evidence_memory"], memory_payload.get("evidence_memory", {}))
            artifacts.write_json(artifact_index["paper_memory"], memory_payload.get("paper_memory", {}))
            artifacts.write_json(artifact_index["concept_memory"], memory_payload.get("concept_memory", {}))
            artifacts.write_json(artifact_index["section_memory"], memory_payload.get("section_memory", {}))
            artifacts.write_json(artifact_index["audit_trail"], memory_payload.get("audit_trail", {}))
        if review_payload is not None:
            artifacts.write_json(artifact_index["review_transcript"], review_payload)
        if survey_draft.figure_paths:
            artifact_index["survey_figure"] = survey_draft.figure_paths[0]
        return artifact_index

    def _build_review_notes(
        self,
        plan: PlanOutput,
        section_drafts: list[SectionDraft],
        evidence_cards: list[EvidenceCard],
        citation_records: list[CitationRecord],
    ) -> str:
        lines = [
            f"Topic: {plan.normalized_topic or plan.topic}",
            f"Section count: {len(section_drafts)}",
            f"Evidence cards: {len(evidence_cards)}",
            f"Citations: {len(citation_records)}",
            "Section summaries:",
        ]
        for draft in section_drafts[:6]:
            lines.append(f"- {draft.title}: {draft.summary}")
        if citation_records:
            lines.append("Top citations:")
            for reference_line in render_author_year_bibliography(citation_records[: min(5, len(citation_records))]):
                lines.append(f"- {reference_line}")
        return "\n".join(lines)

    def _maybe_refine_survey(
        self,
        *,
        run_id: str,
        plan: PlanOutput,
        survey_draft: SurveyDraft,
        section_drafts: list[SectionDraft],
        evidence_cards: list[EvidenceCard],
        citation_records: list[CitationRecord],
        run_dir: Path,
        enabled: bool,
    ) -> tuple[SurveyDraft, dict[str, Any] | None]:
        if not enabled:
            return survey_draft, None
        if not hasattr(self.llm, "complete"):
            self.logger.info("Review loop skipped for %s because the active LLM has no complete() method.", run_id)
            return survey_draft, None
        try:
            orchestrator = BoundedReviewOrchestrator(
                AgentLoop(self.llm, self.skill_manager, max_tool_rounds=4),
                max_rounds=max(1, self.settings.survey_refine_rounds),
                transcript_dir=run_dir / "review",
            )
            review_result = orchestrator.run(
                subject=plan.normalized_topic or plan.topic,
                draft_text=survey_draft.markdown,
                evidence_notes=self._build_review_notes(plan, section_drafts, evidence_cards, citation_records),
                stage="survey",
            )
        except Exception as exc:  # pragma: no cover - optional refinement should not block survey output
            self.logger.warning("Review loop skipped for %s: %s", run_id, exc)
            return survey_draft, None

        payload = {
            "subject": review_result.subject,
            "status": review_result.status,
            "rounds": review_result.rounds,
            "transcript": [asdict(turn) for turn in review_result.transcript],
            "final_text": review_result.final_text,
        }
        if review_result.final_text.strip() and review_result.final_text != survey_draft.markdown:
            survey_draft = survey_draft.model_copy(
                update={
                    "markdown": review_result.final_text,
                    "word_count": len(review_result.final_text.split()),
                }
            )
        return survey_draft, payload

    def _register_research_image_skill(self, run_dir: Path) -> None:
        client = ResearchImageClient(
            api_base_url=self.settings.openai_image_api_base_url,
            api_key=self.settings.openai_image_api_key,
            response_model=self.settings.openai_image_response_model,
            image_model=self.settings.openai_image_model,
            output_dir=run_dir / "figures",
            timeout=self.settings.openai_image_timeout,
        )
        for tool in build_research_image_tools(client):
            self.skill_manager.register_tool(tool, replace=True)

    def _maybe_generate_research_figure(
        self,
        run_id: str,
        run_dir: Path,
        plan: PlanOutput,
        section_plans: list[SectionPlan],
        section_drafts: list[SectionDraft],
        evidence_cards: list[EvidenceCard],
    ) -> list[str]:
        prompt, labels = self._build_research_figure_prompt(plan, section_plans, section_drafts, evidence_cards)
        result = self.skill_manager.execute(
            "generate_research_figure",
            {
                "prompt": prompt,
                "filename": f"{run_id}-survey-figure.png",
                "size": "1536x1024",
                "style": "clean publication-ready schematic",
                "labels": labels,
            },
            stage="export",
        )
        if not result.get("ok"):
            self.logger.info("Research figure skipped for %s: %s", run_id, result.get("message", "unknown error"))
            return []
        artifact_path = result.get("artifact_path")
        if not isinstance(artifact_path, str) or not artifact_path:
            return []
        return [self._relative_run_path(run_dir, artifact_path)]

    def _build_research_figure_prompt(
        self,
        plan: PlanOutput,
        section_plans: list[SectionPlan],
        section_drafts: list[SectionDraft],
        evidence_cards: list[EvidenceCard],
    ) -> tuple[str, list[str]]:
        body_titles = [draft.title for draft in section_drafts if draft.title.lower() not in {"introduction", "conclusion"}]
        if not body_titles:
            body_titles = [section.title for section in section_plans]
        labels = ["Abstract", "Survey Methodology", *body_titles[:4], "Conclusion"]
        prompt = (
            f"Create a clean publication-style schematic for a literature review on {plan.normalized_topic or plan.topic}. "
            f"Depict the review structure using the sections: {', '.join(body_titles[:5])}. "
            "Use a journal-style layout with legible labels, compact boxes, neutral colors, and minimal decoration. "
            "The figure should read like a taxonomy or review roadmap rather than a decorative illustration."
        )
        return prompt, labels[:8]

    @staticmethod
    def _relative_run_path(run_dir: Path, artifact_path: str) -> str:
        path = Path(artifact_path)
        try:
            return path.relative_to(run_dir).as_posix()
        except ValueError:
            return path.as_posix()

    def _render_references(self, evidence_cards: list[EvidenceCard]) -> list[str]:
        reference_lines: list[str] = []
        seen: set[str] = set()
        for card in sorted(evidence_cards, key=lambda item: item.evidence_id):
            key = card.source_id or card.source_url or card.evidence_id
            if key in seen:
                continue
            seen.add(key)
            locator = f" · {card.locator}" if card.locator else ""
            source_url = f" · {card.source_url}" if card.source_url else ""
            reference_lines.append(f"{len(reference_lines) + 1}. {card.title}{locator}{source_url} [{card.evidence_id}]")
        return reference_lines

    def _render_figure_block(self, figure_paths: list[str], title: str) -> list[str]:
        lines: list[str] = []
        for index, figure_path in enumerate(figure_paths, start=1):
            display_path = figure_path.replace("\\", "/")
            lines.append(f"![Figure {index}. {title}]({display_path})")
            lines.append("")
            lines.append(f"_Figure {index}. Optional research figure generated by the harness._")
            lines.append("")
        return lines

    def _compose_abstract(
        self,
        plan: PlanOutput,
        retrieval_results: list[RetrievalResult],
        evidence_cards: list[EvidenceCard],
        section_drafts: list[SectionDraft],
    ) -> str:
        focus_titles = [draft.title for draft in section_drafts if draft.title.lower() not in {"introduction", "survey methodology", "conclusion"}]
        focus = ", ".join(focus_titles[:3]) if focus_titles else "the main method families"
        query_count = len(retrieval_results)
        evidence_count = len(evidence_cards)
        return (
            f"This literature review surveys {plan.normalized_topic or plan.topic} with {query_count} topic-focused search rounds and {evidence_count} deduplicated evidence cards. "
            f"The synthesis is organized around {focus}, emphasizing comparison, evaluation, and open challenges. "
            "The resulting draft keeps claims tied to explicit provenance and preserves a paper-like structure that can be inspected locally."
        )

    def _compose_keywords(self, plan: PlanOutput, section_plans: list[SectionPlan]) -> list[str]:
        keywords: list[str] = []
        topic = (plan.normalized_topic or plan.topic).strip().lower()
        if topic:
            keywords.append(topic)
        for phrase in ["literature review", "survey methodology"]:
            if phrase not in keywords:
                keywords.append(phrase)
        for section in section_plans:
            lowered = section.title.strip().lower()
            if lowered in {"introduction", "conclusion"}:
                continue
            if lowered and lowered not in keywords:
                keywords.append(lowered)
        return keywords[:6]

    def _build_methodology_section(
        self,
        section_plan: SectionPlan,
        plan: PlanOutput,
        retrieval_results: list[RetrievalResult],
        evidence_cards: list[EvidenceCard],
    ) -> SectionDraft:
        support_cards = evidence_cards[: max(1, min(len(evidence_cards), self.settings.survey_claims_per_section))]
        support_ids = [card.evidence_id for card in support_cards]
        queries = "; ".join(plan.search_queries[: self.settings.survey_max_queries])
        claims = [
            Claim(
                claim_id=f"{section_plan.section_id}.c1",
                text=f"The review used {len(retrieval_results)} search batches spanning the queries: {queries}.",
                evidence_ids=support_ids,
                confidence=0.96,
            ),
            Claim(
                claim_id=f"{section_plan.section_id}.c2",
                text=f"The search results were deduplicated into {len(evidence_cards)} evidence cards before section drafting.",
                evidence_ids=support_ids,
                confidence=0.94,
            ),
        ]
        paragraphs = [
            DraftParagraph(
                paragraph_id=f"{section_plan.section_id}.p1",
                text=" ".join(self._claim_to_sentence(claim, evidence_cards) for claim in claims),
                claim_ids=[claim.claim_id for claim in claims],
            )
        ]
        return SectionDraft(
            section_id=section_plan.section_id,
            title=section_plan.title,
            summary=f"{section_plan.title} documents how the corpus was assembled and normalized for the review.",
            claims=claims,
            paragraphs=paragraphs,
            evidence_ids=section_plan.evidence_ids,
            status="deterministic",
        )

    def _build_conclusion_section(
        self,
        section_plan: SectionPlan,
        plan: PlanOutput,
        prior_drafts: list[SectionDraft],
        evidence_cards: list[EvidenceCard],
    ) -> SectionDraft:
        support_cards = evidence_cards[-max(1, min(len(evidence_cards), self.settings.survey_claims_per_section)) :]
        support_ids = [card.evidence_id for card in support_cards]
        focus_titles = [draft.title for draft in prior_drafts if draft.title.lower() not in {"survey methodology", "conclusion"}]
        focus = ", ".join(focus_titles[-3:]) if focus_titles else (plan.normalized_topic or plan.topic)
        claims = [
            Claim(
                claim_id=f"{section_plan.section_id}.c1",
                text=f"The review concludes that {focus} captures the dominant structure of the literature on {plan.normalized_topic or plan.topic}.",
                evidence_ids=support_ids,
                confidence=0.92,
            ),
            Claim(
                claim_id=f"{section_plan.section_id}.c2",
                text="Future work remains concentrated on evaluation rigor, long-horizon consistency, and stronger provenance-aware synthesis.",
                evidence_ids=support_ids,
                confidence=0.9,
            ),
        ]
        paragraphs = [
            DraftParagraph(
                paragraph_id=f"{section_plan.section_id}.p1",
                text=" ".join(self._claim_to_sentence(claim, evidence_cards) for claim in claims),
                claim_ids=[claim.claim_id for claim in claims],
            )
        ]
        return SectionDraft(
            section_id=section_plan.section_id,
            title=section_plan.title,
            summary=f"{section_plan.title} synthesizes the review's main takeaways and remaining open problems.",
            claims=claims,
            paragraphs=paragraphs,
            evidence_ids=section_plan.evidence_ids,
            status="deterministic",
        )

    @staticmethod
    def _is_methodology_section(title: str) -> bool:
        lower = title.lower()
        return "methodolog" in lower or "search strategy" in lower

    @staticmethod
    def _is_conclusion_section(title: str) -> bool:
        return "conclusion" in title.lower()

    def _derive_citation_key(self, hit: SearchHit) -> str:
        if hit.citation_key:
            return hit.citation_key
        if hit.authors:
            surname = self._author_surname(hit.authors[0])
        else:
            tokens = self._tokenize(hit.title)
            surname = tokens[0] if tokens else "source"
        year = str(hit.year) if hit.year is not None else "n.d."
        return self._slugify(f"{surname}{year}")

    def _build_run_id(self, topic: str) -> str:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        return f"{self._slugify(topic)[:40] or 'survey'}-{stamp}"

    def _build_locator(self, hit: SearchHit) -> str:
        locator_parts = [part for part in [hit.doc_id, hit.chunk_id] if part]
        if locator_parts:
            return ":".join(locator_parts)
        return hit.url

    def _card_tags(self, plan: PlanOutput, query: str, hit: SearchHit) -> list[str]:
        tags = self._tokenize(query)[:3]
        tags.extend(self._tokenize(plan.normalized_topic or plan.topic)[:2])
        if hit.source != "sciverse":
            tags.append(hit.source)
        return sorted(set(tags))

    def _evidence_score(self, title: str, purpose: str, card: EvidenceCard, query_plan: list[str]) -> float:
        section_tokens = set(self._tokenize(title) + self._tokenize(purpose) + self._tokenize(" ".join(query_plan)))
        card_tokens = set(self._tokenize(card.title) + self._tokenize(card.summary) + self._tokenize(card.quote))
        overlap = len(section_tokens & card_tokens)
        score = overlap + card.confidence
        if card.source_kind == "mineru":
            score += 0.5
        return score

    def _section_purpose(self, title: str) -> str:
        lower = title.lower()
        if "intro" in lower:
            return "Set scope, audience, and survey contribution."
        if "methodolog" in lower or "search strategy" in lower:
            return "Explain the corpus assembly and screening strategy used for the survey."
        if "taxonomy" in lower or "approach" in lower:
            return "Organize the literature into the main method families and axes of variation."
        if "comparative" in lower or "analysis" in lower:
            return "Compare the main method families and how they differ."
        if "evaluation" in lower or "benchmark" in lower:
            return "Summarize evaluation criteria, datasets, and benchmark practices."
        if "challenge" in lower or "future" in lower or "direction" in lower:
            return "Describe open gaps, limitations, and future work."
        if "conclusion" in lower:
            return "Synthesize the review's main takeaways and future directions."
        return f"Summarize the evidence most relevant to {title}."
    def _normalize_hits(self, raw: dict[str, Any], query: str, source: str) -> list[SearchHit]:
        if not isinstance(raw, dict) or not raw.get("ok", True):
            return []
        payload = raw.get("hits") or raw.get("results") or raw.get("data") or []
        if isinstance(payload, dict):
            payload = payload.get("hits") or payload.get("results") or payload.get("items") or []
        if not isinstance(payload, list):
            return []
        hits: list[SearchHit] = []
        for index, item in enumerate(payload, start=1):
            if not isinstance(item, dict):
                continue
            title = self._first_text(item, ["title", "paper_title", "name"], default=query)
            snippet = self._first_text(item, ["text", "snippet", "abstract", "content", "summary"], default="")
            url = self._first_text(item, ["url", "source_url", "paper_url", "pdf_url"], default="")
            source_id = self._first_text(item, ["source_id", "doc_id", "chunk_id", "id"], default=f"{self._slugify(query)}-{index:02d}")
            hits.append(
                SearchHit(
                    source_id=source_id,
                    title=title,
                    url=url,
                    score=float(item.get("score") or item.get("relevance") or 0.0),
                    snippet=snippet,
                    doc_id=self._first_text(item, ["doc_id"], default=""),
                    chunk_id=self._first_text(item, ["chunk_id"], default=""),
                    year=self._coerce_int(item.get("year")),
                    authors=[author for author in self._coerce_list(item.get("authors")) if isinstance(author, str)],
                    venue=self._first_text(item, ["venue", "journal", "conference", "publication"], default=""),
                    doi=self._first_text(item, ["doi", "DOI"], default=""),
                    publication_type=self._first_text(item, ["publication_type", "type"], default=""),
                    citation_key=self._first_text(item, ["citation_key", "citekey"], default=""),
                    source=source,
                    metadata=item,
                )
            )
        return hits

    def _mock_hits(self, query: str, query_index: int) -> list[SearchHit]:
        normalized = " ".join(query.split())
        base_slug = self._slugify(normalized)
        return [
            SearchHit(
                source_id=f"mock-{query_index + 1:02d}-1",
                title=f"{normalized.title()} Survey Anchor",
                url="",
                score=0.93,
                snippet=f"This mock evidence suggests {normalized} is usually discussed through retrieval, planning, and evaluation.",
                doc_id=f"mock-doc-{base_slug}-1",
                chunk_id="mock-chunk-1",
                year=2025,
                authors=["Survey Bot", "Harness Lab"],
                venue="Mock Review Journal",
                citation_key=f"surveybot{query_index + 1:02d}",
                source="mock",
                metadata={"query": query, "mock": True},
            ),
            SearchHit(
                source_id=f"mock-{query_index + 1:02d}-2",
                title=f"{normalized.title()} Methods",
                url="",
                score=0.82,
                snippet=f"A second mock chunk for {normalized} emphasizes modular planning and evidence-backed drafting.",
                doc_id=f"mock-doc-{base_slug}-2",
                chunk_id="mock-chunk-2",
                year=2024,
                authors=["Survey Bot"],
                venue="Mock Review Journal",
                citation_key=f"surveybot{query_index + 1:02d}b",
                source="mock",
                metadata={"query": query, "mock": True},
            ),
            SearchHit(
                source_id=f"mock-{query_index + 1:02d}-3",
                title=f"{normalized.title()} Benchmarks",
                url="",
                score=0.71,
                snippet=f"A third mock chunk notes that {normalized} should be evaluated with citation accuracy and structure coverage.",
                doc_id=f"mock-doc-{base_slug}-3",
                chunk_id="mock-chunk-3",
                year=2023,
                authors=["Harness Lab"],
                venue="Mock Review Journal",
                citation_key=f"surveylab{query_index + 1:02d}",
                source="mock",
                metadata={"query": query, "mock": True},
            ),
        ]

    def _mock_evidence_cards(self, plan: PlanOutput) -> list[EvidenceCard]:
        cards: list[EvidenceCard] = []
        counter = 1
        for query in plan.search_queries[: self.settings.survey_max_queries]:
            for hit in self._mock_hits(query, counter):
                cards.append(
                    EvidenceCard(
                        evidence_id=f"E{len(cards) + 1:03d}",
                        source_id=hit.source_id,
                        title=hit.title,
                        quote=hit.snippet,
                        summary=self._summarize_text(hit.snippet, limit=180),
                        query=query,
                        locator=self._build_locator(hit),
                        source_kind="mock",
                        confidence=hit.score,
                        authors=hit.authors,
                        year=hit.year,
                        venue=hit.venue,
                        doi=hit.doi,
                        citation_key=hit.citation_key,
                        tags=["mock"],
                    )
                )
            counter += 1
        return cards

    def _build_locator(self, hit: SearchHit) -> str:
        locator_parts = [part for part in [hit.doc_id, hit.chunk_id] if part]
        if locator_parts:
            return ":".join(locator_parts)
        return hit.url

    def _card_tags(self, plan: PlanOutput, query: str, hit: SearchHit) -> list[str]:
        tags = self._tokenize(query)[:3]
        tags.extend(self._tokenize(plan.normalized_topic or plan.topic)[:2])
        if hit.source != "sciverse":
            tags.append(hit.source)
        return sorted(set(tags))

    def _evidence_score(self, title: str, purpose: str, card: EvidenceCard, query_plan: list[str]) -> float:
        section_tokens = set(self._tokenize(title) + self._tokenize(purpose) + self._tokenize(" ".join(query_plan)))
        card_tokens = set(self._tokenize(card.title) + self._tokenize(card.summary) + self._tokenize(card.quote))
        overlap = len(section_tokens & card_tokens)
        score = overlap + card.confidence
        if card.source_kind == "mineru":
            score += 0.5
        return score

    def _section_purpose(self, title: str) -> str:
        lower = title.lower()
        if "intro" in lower:
            return "Set scope, audience, and survey contribution."
        if "background" in lower or "problem" in lower:
            return "Define the problem space and the terms used in the survey."
        if "method" in lower or "approach" in lower:
            return "Compare the main method families and how they differ."
        if "evaluation" in lower or "benchmark" in lower:
            return "Summarize evaluation criteria, datasets, and benchmark practices."
        if "challenge" in lower or "future" in lower or "direction" in lower:
            return "Describe open gaps, limitations, and future work."
        return f"Summarize the evidence most relevant to {title}."

    def _looks_like_parse_candidate(self, url: str) -> bool:
        if not url:
            return False
        lower = url.lower()
        return lower.startswith("http") and (".pdf" in lower or "arxiv" in lower or "download" in lower)

    def _summarize_text(self, text: str, *, limit: int = 180) -> str:
        text = " ".join(text.split())
        if len(text) <= limit:
            return text
        return text[: limit - 1].rstrip() + "…"

    def _slugify(self, text: str) -> str:
        slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
        return slug or "survey"

    def _tokenize(self, text: str) -> list[str]:
        return [token for token in re.findall(r"[a-z0-9]+", text.lower()) if len(token) > 2]

    def _coerce_int(self, value: Any) -> int | None:
        try:
            if value is None or value == "":
                return None
            return int(value)
        except (TypeError, ValueError):
            return None

    def _coerce_list(self, value: Any) -> list[Any]:
        if isinstance(value, list):
            return value
        if value is None:
            return []
        return [value]

    def _first_text(self, item: dict[str, Any], keys: list[str], default: str = "") -> str:
        for key in keys:
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return default
