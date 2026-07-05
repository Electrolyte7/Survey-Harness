from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PlanOutput(BaseModel):
    topic: str
    normalized_topic: str = ""
    search_queries: list[str] = Field(default_factory=list)
    outline: list[str] = Field(default_factory=list)
    writing_constraints: list[str] = Field(default_factory=list)


class SearchHit(BaseModel):
    source_id: str
    title: str = ""
    url: str = ""
    score: float = 0.0
    snippet: str = ""
    doc_id: str = ""
    chunk_id: str = ""
    year: int | None = None
    authors: list[str] = Field(default_factory=list)
    venue: str = ""
    doi: str = ""
    publication_type: str = ""
    citation_key: str = ""
    source: str = "sciverse"
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    query: str
    hits: list[SearchHit] = Field(default_factory=list)
    selected_source_ids: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class EvidenceCard(BaseModel):
    evidence_id: str
    source_id: str
    title: str
    quote: str
    summary: str
    query: str = ""
    locator: str = ""
    source_url: str = ""
    source_kind: str = "sciverse"
    confidence: float = 0.5
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str = ""
    doi: str = ""
    citation_key: str = ""
    tags: list[str] = Field(default_factory=list)


class CitationRecord(BaseModel):
    citation_id: str
    citation_key: str
    display_name: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    title: str = ""
    venue: str = ""
    doi: str = ""
    url: str = ""
    evidence_ids: list[str] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    canonical_key: str = ""
    confidence: float = 0.5
    status: str = "resolved"


class CitationMention(BaseModel):
    mention_id: str
    citation_id: str
    citation_key: str
    section_id: str = ""
    paragraph_id: str = ""
    claim_id: str = ""
    rendered_text: str = ""
    evidence_ids: list[str] = Field(default_factory=list)


class SectionPlan(BaseModel):
    section_id: str
    title: str
    purpose: str
    evidence_ids: list[str] = Field(default_factory=list)
    claim_goals: list[str] = Field(default_factory=list)
    source_queries: list[str] = Field(default_factory=list)


class Claim(BaseModel):
    claim_id: str
    text: str
    evidence_ids: list[str] = Field(default_factory=list)
    confidence: float = 0.5


class DraftParagraph(BaseModel):
    paragraph_id: str
    text: str
    claim_ids: list[str] = Field(default_factory=list)


class SectionDraft(BaseModel):
    section_id: str
    title: str
    summary: str = ""
    claims: list[Claim] = Field(default_factory=list)
    paragraphs: list[DraftParagraph] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    figure_paths: list[str] = Field(default_factory=list)
    status: str = "draft"


class AuditFinding(BaseModel):
    section_id: str = ""
    claim_id: str = ""
    verdict: str
    reason: str
    repair_action: str = "keep"
    severity: str = "info"
    category: str = "section"
    citation_id: str = ""
    reference_key: str = ""
    related_ids: list[str] = Field(default_factory=list)


class SkillManifestEntry(BaseModel):
    name: str
    description: str
    version: str = "0.1.0"
    group: str = "core"
    stage_tags: list[str] = Field(default_factory=list)
    enabled: bool = True
    call_count: int = 0


class SkillManifest(BaseModel):
    run_id: str
    active_stage: str
    stages: dict[str, list[str]] = Field(default_factory=dict)
    bundles: list[dict[str, Any]] = Field(default_factory=list)
    entries: list[SkillManifestEntry] = Field(default_factory=list)


class SurveyRunManifest(BaseModel):
    run_id: str
    topic: str
    normalized_topic: str
    mode: str = "survey"
    created_at: str
    output_dir: str
    model: str = "intern-s2-preview"
    active_stage: str = "survey"
    format_version: str = "literature_review_v1"
    bibliography_style: str = "author-year"
    memory_enabled: bool = False
    review_enabled: bool = False
    plan: PlanOutput
    artifact_index: dict[str, str] = Field(default_factory=dict)
    skill_manifest_path: str = ""


class SurveyDraft(BaseModel):
    title: str
    markdown: str
    section_titles: list[str] = Field(default_factory=list)
    abstract: str = ""
    keywords: list[str] = Field(default_factory=list)
    figure_paths: list[str] = Field(default_factory=list)
    format_version: str = "literature_review_v1"
    citation_style: str = "author-year"
    bibliography_count: int = 0
    audit_summary: dict[str, int] = Field(default_factory=dict)
    word_count: int = 0


class SurveyRunResult(BaseModel):
    run_manifest: SurveyRunManifest
    retrieval_results: list[RetrievalResult] = Field(default_factory=list)
    evidence_cards: list[EvidenceCard] = Field(default_factory=list)
    citation_records: list[CitationRecord] = Field(default_factory=list)
    citation_mentions: list[CitationMention] = Field(default_factory=list)
    citation_audit_findings: list[AuditFinding] = Field(default_factory=list)
    section_plans: list[SectionPlan] = Field(default_factory=list)
    section_drafts: list[SectionDraft] = Field(default_factory=list)
    audit_findings: list[AuditFinding] = Field(default_factory=list)
    draft: SurveyDraft
    skill_manifest: SkillManifest
    artifact_index: dict[str, str] = Field(default_factory=dict)
