from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PlanOutput(BaseModel):
    topic: str
    normalized_topic: str = ""
    search_queries: list[str] = Field(default_factory=list)
    outline: list[str] = Field(default_factory=list)
    writing_constraints: list[str] = Field(default_factory=list)


class Paper(BaseModel):
    paper_id: str
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str | None = None
    abstract: str = ""
    url: str | None = None
    doi: str | None = None
    source: str = "mock"
    metadata: dict[str, Any] = Field(default_factory=dict)


class PaperCollection(BaseModel):
    topic: str
    papers: list[Paper] = Field(default_factory=list)


class EvidenceChunk(BaseModel):
    evidence_id: str
    paper_id: str
    title: str
    text: str
    section: str | None = None
    source: str = "mock"
    relevance: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceLedger(BaseModel):
    topic: str
    evidence: list[EvidenceChunk] = Field(default_factory=list)


class FigureItem(BaseModel):
    figure_id: str
    paper_id: str
    image_path: str
    caption: str = ""
    page: int | None = None
    section: str | None = None
    source: str = "mineru"
    figure_type: str = "unknown"
    relevance_score: float = 0.0
    selected: bool = False
    selected_for_section: str | None = None
    reason: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class FigureCollection(BaseModel):
    topic: str
    figures: list[FigureItem] = Field(default_factory=list)


class OverviewImage(BaseModel):
    topic: str
    image_path: str | None = None
    prompt_path: str | None = None
    model: str = ""
    size: str = ""
    quality: str = ""
    source: str = "none"
    inserted: bool = False
    caption: str = ""
    reason: str = ""
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class TaxonomyCategory(BaseModel):
    name: str
    description: str
    representative_paper_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)


class MethodComparisonItem(BaseModel):
    method: str
    core_idea: str
    strengths: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    representative_paper_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)


class ChallengeItem(BaseModel):
    challenge: str
    description: str
    evidence_ids: list[str] = Field(default_factory=list)


class SynthesisOutput(BaseModel):
    topic: str
    taxonomy: list[TaxonomyCategory] = Field(default_factory=list)
    method_comparison: list[MethodComparisonItem] = Field(default_factory=list)
    open_challenges: list[ChallengeItem] = Field(default_factory=list)
    section_plan: list[str] = Field(default_factory=list)


class SurveyDraft(BaseModel):
    topic: str
    markdown: str
    used_paper_ids: list[str] = Field(default_factory=list)
    used_evidence_ids: list[str] = Field(default_factory=list)


class VerificationIssue(BaseModel):
    issue_type: str
    severity: str
    message: str
    location: str | None = None
    suggestion: str | None = None


class ClaimCheck(BaseModel):
    claim_id: str = ""
    claim: str
    status: str
    evidence_ids: list[str] = Field(default_factory=list)
    reason: str = ""
    suggestion: str | None = None


class VerificationReport(BaseModel):
    topic: str
    passed: bool
    issues: list[VerificationIssue] = Field(default_factory=list)
    supported_claims: int = 0
    unsupported_claims: int = 0
    missing_references: list[str] = Field(default_factory=list)
    invented_references: list[str] = Field(default_factory=list)
    claim_checks: list[ClaimCheck] = Field(default_factory=list)


class FinalSurvey(BaseModel):
    topic: str
    markdown: str
    verification_passed: bool
    artifacts: dict[str, str] = Field(default_factory=dict)
