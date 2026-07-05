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


def _no_dotenv(monkeypatch) -> None:
    monkeypatch.setattr(config, "load_dotenv", lambda dotenv_path=None: True)
    monkeypatch.delenv("INTERN_S2_API_KEY", raising=False)
    monkeypatch.delenv("INTERN_API_KEY", raising=False)
    monkeypatch.delenv("INTERN_S2_API_KEYS", raising=False)
    monkeypatch.delenv("INTERN_S2_MAX_CONCURRENCY", raising=False)


def test_load_settings_parses_and_dedupes_multiple_intern_keys(monkeypatch) -> None:
    _no_dotenv(monkeypatch)
    monkeypatch.setenv("INTERN_S2_API_KEY", "key-one")
    monkeypatch.setenv("INTERN_S2_API_KEYS", "key-two, key-three,\nkey-one")  # dup + whitespace

    settings = config.load_settings()

    assert settings.intern_api_keys == ["key-one", "key-two", "key-three"]
    assert settings.intern_api_key == "key-one"  # first key stays primary (back-compat)
    assert settings.intern_max_concurrency == 1  # sequential by default (round-robins keys)


def test_load_settings_single_key_stays_sequential_by_default(monkeypatch) -> None:
    _no_dotenv(monkeypatch)
    monkeypatch.setenv("INTERN_S2_API_KEY", "only-key")

    settings = config.load_settings()

    assert settings.intern_api_keys == ["only-key"]
    assert settings.intern_max_concurrency == 1


def test_load_settings_max_concurrency_override(monkeypatch) -> None:
    _no_dotenv(monkeypatch)
    monkeypatch.setenv("INTERN_S2_API_KEY", "key-one")
    monkeypatch.setenv("INTERN_S2_API_KEYS", "key-two")
    monkeypatch.setenv("INTERN_S2_MAX_CONCURRENCY", "7")

    settings = config.load_settings()

    assert settings.intern_max_concurrency == 7


def test_load_settings_no_keys_yields_empty_list(monkeypatch) -> None:
    _no_dotenv(monkeypatch)

    settings = config.load_settings()

    assert settings.intern_api_keys == []
    assert settings.intern_api_key is None
    assert settings.intern_max_concurrency == 1


def test_load_settings_reads_image_and_figure_options(monkeypatch, tmp_path: Path) -> None:
    _no_dotenv(monkeypatch)
    style = tmp_path / "style.png"
    monkeypatch.setenv("OPENAI_IMAGE_QUALITY", "low")
    monkeypatch.setenv("OPENAI_IMAGE_RESPONSE_FORMAT", "url")
    monkeypatch.setenv("OPENAI_IMAGE_STYLE_REFERENCE", str(style))
    monkeypatch.setenv("FIGURE_MAX_PAPERS", "4")

    settings = config.load_settings()

    assert settings.openai_image_quality == "low"
    assert settings.openai_image_response_format == "url"
    assert settings.openai_image_style_reference == style
    assert settings.figure_max_papers == 4
