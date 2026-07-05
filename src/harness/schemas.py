from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

# ---------------------------------------------------------------------------
# Stage 1: plan
# ---------------------------------------------------------------------------


class PlanOutput(BaseModel):
    topic: str
    normalized_topic: str = ""
    search_queries: list[str] = Field(default_factory=list)
    outline: list[str] = Field(default_factory=list)
    writing_constraints: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage 2: discover
# ---------------------------------------------------------------------------


class PaperRef(BaseModel):
    """A discovered paper. Fields mirror Sciverse PaperMetadata where possible."""

    paper_id: str  # stable slug, e.g. "ha2018-world-models"
    title: str = ""
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str = ""
    doi: str = ""
    doc_id: str = ""  # Sciverse doc_id, used to scope evidence retrieval
    unique_id: str = ""  # Sciverse unique_id, used for relation/citation graph
    url: str = ""
    abstract: str = ""
    source: str = "sciverse"  # sciverse | arxiv | fixture
    matched_queries: list[str] = Field(default_factory=list)
    score: float = 0.0  # final blended quality+recency rank score
    # arXiv / citation / ranking signals (all optional; defaulted so existing
    # data and tests still validate).
    arxiv_id: str = ""
    published_date: str = ""  # full ISO date when known (arXiv); Sciverse gives only year
    citation_count: int | None = None  # from Semantic Scholar enrichment
    quality_score: float | None = None  # ranking transparency
    recency_score: float | None = None


class Discovery(BaseModel):
    topic: str
    papers: list[PaperRef] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage 3a: evidence bank (persisted as JSONL)
# ---------------------------------------------------------------------------

# claim_type is one of: problem | method | architecture | experiment | result | limitation
# source_kind is one of: abstract | main | table | figure_caption | unknown


class Evidence(BaseModel):
    evidence_id: str  # "{paper_id}#{n}"
    paper_id: str
    doc_id: str = ""
    chunk_id: str = ""
    claim_type: str = "method"
    evidence_text: str = ""  # verbatim snippet from the source
    section: str = ""
    page: int | None = None
    offset: int | None = None
    source_kind: str = "unknown"
    score: float = 0.0


# ---------------------------------------------------------------------------
# Stage 3b: paper cards (grounded on evidence only)
# ---------------------------------------------------------------------------


class PaperCard(BaseModel):
    paper_id: str
    title: str = ""
    year: int | None = None
    venue: str = ""
    task: str = ""
    core_idea: str = ""
    method: str = ""
    architecture: str = ""
    training_objective: str = ""
    data_or_env: str = ""
    evaluation: str = ""
    main_results: str = ""
    limitations: str = ""
    relation_prior: str = ""
    relation_future: str = ""
    evidence_ids: list[str] = Field(default_factory=list)
    # Fields the model could not ground in evidence (anti-hallucination signal).
    insufficient_evidence: list[str] = Field(default_factory=list)


class Cards(BaseModel):
    topic: str
    cards: list[PaperCard] = Field(default_factory=list)


# Shared by the grounded card builder (CardAgent) and the offline MockLLM so the
# two never drift: which card field each evidence claim_type fills, and which
# fields require grounding (empty ones go into insufficient_evidence).
CARD_FIELD_BY_CLAIM_TYPE = {
    "problem": "task",
    "method": "method",
    "architecture": "architecture",
    "experiment": "evaluation",
    "result": "main_results",
    "limitation": "limitations",
}
CARD_GROUNDED_FIELDS = [
    "task", "core_idea", "method", "architecture", "training_objective",
    "data_or_env", "evaluation", "main_results", "limitations",
    "relation_prior", "relation_future",
]


# ---------------------------------------------------------------------------
# Stage 4: taxonomy + timeline
# ---------------------------------------------------------------------------


class TaxonomyNode(BaseModel):
    name: str
    description: str = ""
    paper_ids: list[str] = Field(default_factory=list)
    children: list["TaxonomyNode"] = Field(default_factory=list)


class TimelineEntry(BaseModel):
    year: int | None = None
    paper_id: str = ""
    title: str = ""
    contribution: str = ""
    evidence_ids: list[str] = Field(default_factory=list)
    relations: list[str] = Field(default_factory=list)


class PaperLabels(BaseModel):
    # `model_type` would otherwise collide with pydantic's protected "model_" namespace.
    model_config = ConfigDict(protected_namespaces=())

    paper_id: str
    function: list[str] = Field(default_factory=list)
    domain: list[str] = Field(default_factory=list)
    model_type: list[str] = Field(default_factory=list)
    supervision: list[str] = Field(default_factory=list)


class TaxonomyResult(BaseModel):
    topic: str
    roots: list[TaxonomyNode] = Field(default_factory=list)
    labels: list[PaperLabels] = Field(default_factory=list)
    timeline: list[TimelineEntry] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage 5: survey draft (sentence-level claims with citations)
# ---------------------------------------------------------------------------


class Claim(BaseModel):
    claim_id: str
    section_id: str = ""
    sentence: str = ""
    claim_type: str = "statement"
    citations: list[str] = Field(default_factory=list)  # evidence_ids
    # True for transitions / author framing / future work that legitimately
    # carry no citation. Factual sentences must NOT be speculation.
    is_speculation: bool = False


class SurveySection(BaseModel):
    section_id: str
    title: str = ""
    claims: list[Claim] = Field(default_factory=list)


class SurveyDraft(BaseModel):
    topic: str
    title: str = ""
    subtitle: str = ""
    sections: list[SurveySection] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage 6: verification
# ---------------------------------------------------------------------------

# status is one of:
#   supported | partially_supported | unsupported | overclaim | uncited | not_applicable


class Verdict(BaseModel):
    claim_id: str
    status: str = "unsupported"
    reason: str = ""
    checked_citations: list[str] = Field(default_factory=list)
    strict: bool = False  # True when routed through the numeric/superlative check


class VerifiedSurvey(BaseModel):
    draft: SurveyDraft
    verdicts: list[Verdict] = Field(default_factory=list)
    summary: dict[str, int] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Optional visual artifacts
# ---------------------------------------------------------------------------


class FigureItem(BaseModel):
    figure_id: str
    paper_id: str
    image_path: str
    caption: str = ""
    page: int | None = None
    section: str | None = None
    source: str = "unknown"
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


# ---------------------------------------------------------------------------
# Skills manifest
# ---------------------------------------------------------------------------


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
