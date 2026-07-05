from __future__ import annotations

from dataclasses import dataclass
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
    openai_api_key: str | None = None
    openai_image_api_base_url: str | None = None
    openai_image_model: str = "gpt-image-2"
    openai_image_size: str = "1536x1024"
    openai_image_quality: str = "medium"
    openai_image_response_format: str = "b64_json"
    openai_image_timeout: int = 120
    openai_image_style_reference: Path | None = None
    enable_overview_image: bool = True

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
    return Settings(
        intern_api_base=os.getenv("INTERN_S2_API_BASE_URL")
        or os.getenv("INTERN_API_BASE", "https://chat.intern-ai.org.cn"),
        intern_api_endpoint=os.getenv("INTERN_API_ENDPOINT", "/api/v1/chat/completions"),
        intern_api_key=os.getenv("INTERN_S2_API_KEY") or os.getenv("INTERN_API_KEY") or None,
        intern_model=os.getenv("INTERN_S2_MODEL") or os.getenv("INTERN_MODEL", "intern-s2-preview"),
        intern_timeout=int(os.getenv("INTERN_S2_TIMEOUT_SECONDS") or os.getenv("INTERN_TIMEOUT", "60")),
        intern_thinking_mode=_env_bool("INTERN_S2_THINKING_MODE", default=True),
        intern_max_retries=int(os.getenv("INTERN_S2_MAX_RETRIES", "3")),
        openai_api_key=os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_IMAGE_API_KEY") or None,
        openai_image_api_base_url=os.getenv("OPENAI_IMAGE_API_BASE_URL") or None,
        openai_image_model=os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-2"),
        openai_image_size=os.getenv("OPENAI_IMAGE_SIZE", "1536x1024"),
        openai_image_quality=os.getenv("OPENAI_IMAGE_QUALITY", "medium"),
        openai_image_response_format=os.getenv("OPENAI_IMAGE_RESPONSE_FORMAT", "b64_json"),
        openai_image_timeout=int(os.getenv("OPENAI_IMAGE_TIMEOUT") or os.getenv("OPENAI_IMAGE_TIMEOUT_SECONDS", "120")),
        openai_image_style_reference=_env_path("OPENAI_IMAGE_STYLE_REFERENCE"),
        enable_overview_image=_env_bool("ENABLE_OVERVIEW_IMAGE", default=True),
        output_dir=Path(os.getenv("OUTPUT_DIR", "outputs")),
        log_dir=Path(os.getenv("LOG_DIR", "logs")),
    )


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
