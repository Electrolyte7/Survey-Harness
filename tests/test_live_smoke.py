from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import pytest

from src.harness.config import load_settings
from src.harness.llm.intern_s2 import InternS2Client
from src.harness.pipeline import HarnessPipeline


def _skip_if_missing_live_credentials() -> None:
    settings = load_settings()
    if not settings.intern_api_key:
        pytest.skip("INTERN_S2_API_KEY / INTERN_API_KEY is required for the real API smoke test.")
    if not os.getenv("SCIVERSE_API_TOKEN"):
        pytest.skip("SCIVERSE_API_TOKEN is required for the real API smoke test.")


def test_real_api_survey_smoke(tmp_path: Path) -> None:
    _skip_if_missing_live_credentials()
    settings = replace(load_settings(), allow_mock_fallback=False, output_dir=tmp_path / "outputs", log_dir=tmp_path / "logs")
    llm = InternS2Client(settings=settings)
    pipeline = HarnessPipeline(force_mock=False, settings=settings, llm=llm)

    result = pipeline.run_survey("World Models")
    run_dir = Path(result.run_manifest.output_dir)

    assert run_dir.exists()
    assert (run_dir / "survey.md").exists()
    assert (run_dir / "retrieval_results.json").exists()
    assert result.retrieval_results
    assert result.evidence_cards
    assert all(hit.source != "mock" for retrieval in result.retrieval_results for hit in retrieval.hits)
    assert all(card.source_kind != "mock" for card in result.evidence_cards)
    assert result.draft.format_version == settings.survey_output_format


def test_real_api_optional_image_smoke(tmp_path: Path) -> None:
    _skip_if_missing_live_credentials()
    image_key = os.getenv("OPENAI_IMAGE_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not image_key:
        pytest.skip("OPENAI_IMAGE_API_KEY / OPENAI_API_KEY is required for the optional image smoke test.")
    if not _env_truthy(os.getenv("ENABLE_RESEARCH_FIGURES")):
        pytest.skip("ENABLE_RESEARCH_FIGURES must be enabled to exercise the image skill.")

    settings = replace(
        load_settings(),
        allow_mock_fallback=False,
        enable_research_figures=True,
        output_dir=tmp_path / "outputs",
        log_dir=tmp_path / "logs",
    )
    llm = InternS2Client(settings=settings)
    pipeline = HarnessPipeline(force_mock=False, settings=settings, llm=llm)

    result = pipeline.run_survey("World Models", include_research_figure=True)
    run_dir = Path(result.run_manifest.output_dir)

    assert run_dir.exists()
    assert result.draft.figure_paths
    for relative_path in result.draft.figure_paths:
        assert (run_dir / relative_path).exists(), relative_path


def _env_truthy(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "on"}
