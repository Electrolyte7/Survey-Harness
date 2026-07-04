from __future__ import annotations

from pathlib import Path

from src.harness import config
from src.harness.config import Settings


def test_default_intern_endpoint_matches_official_api_path() -> None:
    settings = Settings(
        intern_api_base="https://chat.intern-ai.org.cn",
        intern_api_endpoint="/api/v1/chat/completions",
        intern_api_key=None,
        intern_model="intern-s2-preview",
        intern_timeout=60,
        intern_thinking_mode=True,
        intern_max_retries=3,
        output_dir=None,
        log_dir=None,
    )

    assert settings.intern_api_url == "https://chat.intern-ai.org.cn/api/v1/chat/completions"


def test_intern_api_url_does_not_duplicate_api_v1_when_base_already_includes_it() -> None:
    settings = Settings(
        intern_api_base="https://chat.intern-ai.org.cn/api/v1",
        intern_api_endpoint="/api/v1/chat/completions",
        intern_api_key=None,
        intern_model="intern-s2-preview",
        intern_timeout=60,
        intern_thinking_mode=True,
        intern_max_retries=3,
        output_dir=None,
        log_dir=None,
    )

    assert settings.intern_api_url == "https://chat.intern-ai.org.cn/api/v1/chat/completions"


def test_load_settings_uses_explicit_dotenv_path(monkeypatch) -> None:
    seen = {}

    def fake_load_dotenv(dotenv_path=None):
        seen["dotenv_path"] = dotenv_path
        return True

    monkeypatch.setattr(config, "load_dotenv", fake_load_dotenv)

    config.load_settings()

    assert seen["dotenv_path"] == Path(".env")
