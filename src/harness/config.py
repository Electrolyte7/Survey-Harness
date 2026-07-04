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
    output_dir: Path
    log_dir: Path

    @property
    def intern_api_url(self) -> str:
        endpoint = self.intern_api_endpoint.strip()
        if endpoint.startswith("http://") or endpoint.startswith("https://"):
            return endpoint
        base = self.intern_api_base.rstrip("/") + "/"
        return urljoin(base, endpoint.lstrip("/"))


def load_settings() -> Settings:
    load_dotenv()
    return Settings(
        intern_api_base=os.getenv("INTERN_API_BASE", "https://chat.intern-ai.org.cn"),
        intern_api_endpoint=os.getenv("INTERN_API_ENDPOINT", "/v1/chat/completions"),
        intern_api_key=os.getenv("INTERN_API_KEY") or None,
        intern_model=os.getenv("INTERN_MODEL", "Intern-S2-Preview"),
        intern_timeout=int(os.getenv("INTERN_TIMEOUT", "60")),
        output_dir=Path(os.getenv("OUTPUT_DIR", "outputs")),
        log_dir=Path(os.getenv("LOG_DIR", "logs")),
    )
