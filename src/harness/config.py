from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    intern_api_base: str = "https://chat.intern-ai.org.cn"
    intern_api_endpoint: str = "/api/v1/chat/completions"
    intern_api_key: str | None = None
    intern_api_keys: list[str] | None = None
    intern_model: str = "intern-s2-preview"
    intern_timeout: int = 60
    intern_thinking_mode: bool = False
    intern_max_retries: int = 3
    plan_max_retries: int = 1
    survey_max_queries: int = 4
    survey_hits_per_query: int = 3
    survey_max_sections: int = 6
    survey_claims_per_section: int = 3
    survey_paragraphs_per_section: int = 2
    survey_refine_rounds: int = 1
    survey_output_format: str = "literature_review_v1"
    allow_mock_fallback: bool = True
    enable_memory: bool = False
    memory_dir: Path = Path(".harness/memory")
    memory_top_k: int = 5
    enable_review_loop: bool = False
    enable_research_figures: bool = False
    openai_image_api_base_url: str = "https://agiapi.cloud"
    openai_image_api_key: str | None = None
    openai_image_response_model: str = "gpt-5.5"
    openai_image_model: str = "gpt-image-2"
    openai_image_timeout: int = 120
    image_artifact_dir: Path = Path(".harness/artifacts/images")
    output_dir: Path = Path("outputs")
    log_dir: Path = Path("logs")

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
    intern_api_keys = _env_list("INTERN_S2_API_KEYS") or _env_list("INTERN_API_KEYS")
    intern_api_key = os.getenv("INTERN_S2_API_KEY") or os.getenv("INTERN_API_KEY") or (intern_api_keys[0] if intern_api_keys else None)
    if intern_api_key and intern_api_key not in intern_api_keys:
        intern_api_keys = [intern_api_key, *intern_api_keys]
    return Settings(
        intern_api_base=os.getenv("INTERN_S2_API_BASE_URL") or os.getenv("INTERN_API_BASE", "https://chat.intern-ai.org.cn"),
        intern_api_endpoint=os.getenv("INTERN_API_ENDPOINT", "/api/v1/chat/completions"),
        intern_api_key=intern_api_key,
        intern_api_keys=intern_api_keys or None,
        intern_model=os.getenv("INTERN_S2_MODEL") or os.getenv("INTERN_MODEL", "intern-s2-preview"),
        intern_timeout=_env_int("INTERN_S2_TIMEOUT_SECONDS", default=60),
        intern_thinking_mode=_env_bool("INTERN_S2_THINKING_MODE", default=False),
        intern_max_retries=_env_int("INTERN_S2_MAX_RETRIES", default=3),
        plan_max_retries=_env_int("PLAN_MAX_RETRIES", default=1),
        survey_max_queries=_env_int("SURVEY_MAX_QUERIES", default=4),
        survey_hits_per_query=_env_int("SURVEY_HITS_PER_QUERY", default=3),
        survey_max_sections=_env_int("SURVEY_MAX_SECTIONS", default=6),
        survey_claims_per_section=_env_int("SURVEY_CLAIMS_PER_SECTION", default=3),
        survey_paragraphs_per_section=_env_int("SURVEY_PARAGRAPHS_PER_SECTION", default=2),
        survey_refine_rounds=_env_int("SURVEY_REFINE_ROUNDS", default=1),
        survey_output_format=os.getenv("SURVEY_OUTPUT_FORMAT", "literature_review_v1"),
        allow_mock_fallback=_env_bool("ALLOW_MOCK_FALLBACK", default=True),
        enable_memory=_env_bool("ENABLE_MEMORY", default=False),
        memory_dir=Path(os.getenv("MEMORY_DIR", ".harness/memory")),
        memory_top_k=_env_int("MEMORY_TOP_K", default=5),
        enable_review_loop=_env_bool("ENABLE_REVIEW_LOOP", default=False),
        enable_research_figures=_env_bool("ENABLE_RESEARCH_FIGURES", default=False),
        openai_image_api_base_url=os.getenv("OPENAI_IMAGE_API_BASE_URL", "https://agiapi.cloud"),
        openai_image_api_key=os.getenv("OPENAI_IMAGE_API_KEY") or os.getenv("OPENAI_API_KEY") or None,
        openai_image_response_model=os.getenv("OPENAI_IMAGE_RESPONSE_MODEL", "gpt-5.5"),
        openai_image_model=os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-2"),
        openai_image_timeout=_env_int("OPENAI_IMAGE_TIMEOUT_SECONDS", default=120),
        image_artifact_dir=Path(os.getenv("IMAGE_ARTIFACT_DIR", ".harness/artifacts/images")),
        output_dir=Path(os.getenv("OUTPUT_DIR", "outputs")),
        log_dir=Path(os.getenv("LOG_DIR", "logs")),
    )


def _env_bool(name: str, *, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, *, default: int) -> int:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _env_list(name: str) -> list[str]:
    value = os.getenv(name)
    if not value:
        return []
    normalized = value.replace("\n", ",")
    return [item.strip() for item in normalized.split(",") if item.strip()]
