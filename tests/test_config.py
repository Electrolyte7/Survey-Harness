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


def test_default_mock_fallback_and_image_gateway_defaults() -> None:
    settings = Settings(
        intern_api_base="https://chat.intern-ai.org.cn",
        intern_api_endpoint="/api/v1/chat/completions",
        intern_api_key=None,
        intern_model="intern-s2-preview",
        intern_timeout=60,
        intern_max_retries=3,
        output_dir=None,
        log_dir=None,
    )

    assert settings.allow_mock_fallback is True
    assert settings.enable_memory is False
    assert settings.enable_review_loop is False
    assert settings.intern_thinking_mode is False
    assert settings.openai_image_api_base_url == "https://agiapi.cloud"


def test_load_settings_uses_explicit_dotenv_path(monkeypatch) -> None:
    seen = {}

    def fake_load_dotenv(dotenv_path=None):
        seen["dotenv_path"] = dotenv_path
        return True

    monkeypatch.setattr(config, "load_dotenv", fake_load_dotenv)

    config.load_settings()

    assert seen["dotenv_path"] == Path(".env")


def test_load_settings_reads_mock_fallback_and_proxy_env(monkeypatch) -> None:
    monkeypatch.setattr(config, "load_dotenv", lambda dotenv_path=None: True)
    monkeypatch.setenv("ALLOW_MOCK_FALLBACK", "false")
    monkeypatch.setenv("ENABLE_MEMORY", "true")
    monkeypatch.setenv("MEMORY_DIR", ".harness/test-memory")
    monkeypatch.setenv("MEMORY_TOP_K", "7")
    monkeypatch.setenv("ENABLE_REVIEW_LOOP", "true")
    monkeypatch.setenv("OPENAI_IMAGE_API_BASE_URL", "https://agiapi.cloud")

    settings = config.load_settings()

    assert settings.allow_mock_fallback is False
    assert settings.enable_memory is True
    assert settings.memory_dir == Path(".harness/test-memory")
    assert settings.memory_top_k == 7
    assert settings.enable_review_loop is True
    assert settings.openai_image_api_base_url == "https://agiapi.cloud"


def test_load_settings_reads_multiple_intern_api_keys(monkeypatch) -> None:
    monkeypatch.setattr(config, "load_dotenv", lambda dotenv_path=None: True)
    monkeypatch.delenv("INTERN_S2_API_KEY", raising=False)
    monkeypatch.delenv("INTERN_API_KEY", raising=False)
    monkeypatch.setenv("INTERN_S2_API_KEYS", " key-a, key-b\nkey-c ")

    settings = config.load_settings()

    assert settings.intern_api_key == "key-a"
    assert settings.intern_api_keys == ["key-a", "key-b", "key-c"]
