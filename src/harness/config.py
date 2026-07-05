from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urljoin

from dotenv import load_dotenv
import os


@dataclass(frozen=True)
class Settings:
    intern_api_base: str
    intern_api_endpoint: str
    intern_api_key: str | None
    intern_model: str
    intern_timeout: int
    intern_thinking_mode: bool
    intern_max_retries: int
    output_dir: Path
    log_dir: Path
    # Survey-stage settings (defaulted so existing Settings(...) callers keep working).
    sciverse_api_base: str = "https://api.sciverse.space"
    sciverse_api_token: str | None = None
    survey_lang: str = "en"
    discover_max_papers: int = 30
    evidence_top_k: int = 6
    # All configured Intern-S2 keys (intern_api_key is always keys[0], kept for
    # backward compat). Multiple keys let concurrent stages round-robin load
    # across keys instead of serializing behind one key's rate limit.
    intern_api_keys: list[str] = field(default_factory=list)
    intern_max_concurrency: int = 1
    # Discovery source: sciverse | arxiv | both.
    survey_source: str = "both"
    # Opt-in: parse arXiv PDFs via MinerU into full-text evidence (else abstract-only).
    arxiv_fulltext_evidence: bool = False
    # Semantic Scholar citation enrichment (quality signal).
    semantic_scholar_api_base: str = "https://api.semanticscholar.org/graph/v1"
    semantic_scholar_api_key: str | None = None
    enable_citation_enrichment: bool = True
    # Quality+recency ranking knobs.
    rank_quality_weight: float = 0.5
    rank_recency_weight: float = 0.5
    rank_recency_halflife_years: float = 3.0
    rank_quality_track_frac: float = 0.35
    rank_recency_track_frac: float = 0.35
    # Context compaction: keep every LLM prompt within a token budget. Dormant
    # (no-op) below budget; activates rank-trim + map-reduce above it.
    compaction_enabled: bool = True
    llm_prompt_budget_tokens: int = 12000
    writer_evidence_top_k: int = 12
    writer_rolling_synthesis: bool = False
    # Optional survey overview image (graphical abstract) via an OpenAI-compatible
    # image endpoint. Opt-in per key: real image only when openai_api_key is set;
    # offline/--mock draws a placeholder. Non-blocking (a failure never breaks a run).
    enable_overview_image: bool = True
    openai_api_key: str | None = None
    openai_image_api_base_url: str | None = None
    openai_image_model: str = "gpt-image-2"
    openai_image_response_model: str = "gpt-5.5"
    openai_image_size: str = "1536x1024"
    openai_image_quality: str = "medium"
    openai_image_response_format: str = "b64_json"
    openai_image_timeout: int = 120
    openai_image_style_reference: Path | None = None
    figure_max_papers: int = 6

    @property
    def intern_api_url(self) -> str:
        endpoint = self.intern_api_endpoint.strip()
        if endpoint.startswith("http://") or endpoint.startswith("https://"):
            return endpoint
        if self.intern_api_base.rstrip("/").endswith("/api/v1") and endpoint.startswith("/api/v1/"):
            endpoint = endpoint[len("/api/v1") :]
        base = self.intern_api_base.rstrip("/") + "/"
        return urljoin(base, endpoint.lstrip("/"))


def load_settings() -> Settings:
    load_dotenv(Path(".env"))

    single_key = os.getenv("INTERN_S2_API_KEY") or os.getenv("INTERN_API_KEY") or None
    extra_keys = _parse_key_list(os.getenv("INTERN_S2_API_KEYS"))
    all_keys: list[str] = []
    for key in ([single_key] if single_key else []) + extra_keys:
        if key and key not in all_keys:
            all_keys.append(key)

    return Settings(
        intern_api_base=os.getenv("INTERN_S2_API_BASE_URL")
        or os.getenv("INTERN_API_BASE", "https://chat.intern-ai.org.cn"),
        intern_api_endpoint=os.getenv("INTERN_API_ENDPOINT", "/api/v1/chat/completions"),
        intern_api_key=all_keys[0] if all_keys else None,
        intern_model=os.getenv("INTERN_S2_MODEL") or os.getenv("INTERN_MODEL", "intern-s2-preview"),
        intern_timeout=int(os.getenv("INTERN_S2_TIMEOUT_SECONDS") or os.getenv("INTERN_TIMEOUT", "60")),
        intern_thinking_mode=_env_bool("INTERN_S2_THINKING_MODE", default=True),
        intern_max_retries=int(os.getenv("INTERN_S2_MAX_RETRIES", "3")),
        sciverse_api_base=os.getenv("SCIVERSE_API_BASE_URL", "https://api.sciverse.space"),
        sciverse_api_token=os.getenv("SCIVERSE_API_TOKEN") or None,
        survey_lang=os.getenv("SURVEY_LANG") or "en",
        discover_max_papers=int(os.getenv("DISCOVER_MAX_PAPERS") or "30"),
        evidence_top_k=int(os.getenv("EVIDENCE_TOP_K") or "6"),
        intern_api_keys=all_keys,
        # Default: SEQUENTIAL (one request at a time), while still round-robining
        # across all configured keys per request. This spreads load over the
        # keys without the request bursts that trip the per-key RPM limit.
        # Raise INTERN_S2_MAX_CONCURRENCY explicitly to opt back into concurrency.
        intern_max_concurrency=int(os.getenv("INTERN_S2_MAX_CONCURRENCY") or "1"),
        survey_source=(os.getenv("SURVEY_SOURCE") or "both").strip().lower(),
        arxiv_fulltext_evidence=_env_bool("ARXIV_FULLTEXT_EVIDENCE", default=False),
        semantic_scholar_api_base=os.getenv("SEMANTIC_SCHOLAR_API_BASE")
        or "https://api.semanticscholar.org/graph/v1",
        semantic_scholar_api_key=os.getenv("SEMANTIC_SCHOLAR_API_KEY") or None,
        enable_citation_enrichment=_env_bool("ENABLE_CITATION_ENRICHMENT", default=True),
        rank_quality_weight=float(os.getenv("RANK_QUALITY_WEIGHT") or "0.5"),
        rank_recency_weight=float(os.getenv("RANK_RECENCY_WEIGHT") or "0.5"),
        rank_recency_halflife_years=float(os.getenv("RANK_RECENCY_HALFLIFE_YEARS") or "3"),
        rank_quality_track_frac=float(os.getenv("RANK_QUALITY_TRACK_FRAC") or "0.35"),
        rank_recency_track_frac=float(os.getenv("RANK_RECENCY_TRACK_FRAC") or "0.35"),
        compaction_enabled=_env_bool("COMPACTION_ENABLED", default=True),
        llm_prompt_budget_tokens=int(os.getenv("LLM_PROMPT_BUDGET_TOKENS") or "12000"),
        writer_evidence_top_k=int(os.getenv("WRITER_EVIDENCE_TOP_K") or "12"),
        writer_rolling_synthesis=_env_bool("WRITER_ROLLING_SYNTHESIS", default=False),
        enable_overview_image=_env_bool("ENABLE_OVERVIEW_IMAGE", default=True),
        openai_api_key=os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_IMAGE_API_KEY") or None,
        openai_image_api_base_url=os.getenv("OPENAI_IMAGE_API_BASE_URL") or None,
        openai_image_model=os.getenv("OPENAI_IMAGE_MODEL") or "gpt-image-2",
        openai_image_response_model=os.getenv("OPENAI_IMAGE_RESPONSE_MODEL") or "gpt-5.5",
        openai_image_size=os.getenv("OPENAI_IMAGE_SIZE") or "1536x1024",
        openai_image_quality=os.getenv("OPENAI_IMAGE_QUALITY") or "medium",
        openai_image_response_format=os.getenv("OPENAI_IMAGE_RESPONSE_FORMAT") or "b64_json",
        openai_image_timeout=int(os.getenv("OPENAI_IMAGE_TIMEOUT_SECONDS") or "120"),
        openai_image_style_reference=_env_path("OPENAI_IMAGE_STYLE_REFERENCE"),
        figure_max_papers=int(os.getenv("FIGURE_MAX_PAPERS") or "6"),
        output_dir=Path(os.getenv("OUTPUT_DIR", "outputs")),
        log_dir=Path(os.getenv("LOG_DIR", "logs")),
    )


def _parse_key_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [part.strip() for part in raw.replace("\n", ",").split(",") if part.strip()]


def _env_bool(name: str, *, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_path(name: str) -> Path | None:
    value = os.getenv(name)
    if value is None or not value.strip():
        return None
    return Path(value.strip())
