from __future__ import annotations

from pathlib import Path

from src.harness.agents.overview_image import OverviewImageAgent, build_overview_image_prompt
from src.harness.config import Settings
from src.harness.schemas import (
    Cards,
    Claim,
    FigureCollection,
    FigureItem,
    PaperCard,
    SurveyDraft,
    SurveySection,
    TaxonomyNode,
    TaxonomyResult,
    VerifiedSurvey,
)


def _settings(tmp_path: Path, *, key: str | None = None) -> Settings:
    return Settings(
        intern_api_base="https://chat.intern-ai.org.cn",
        intern_api_endpoint="/api/v1/chat/completions",
        intern_api_key=None,
        intern_model="intern-s2-preview",
        intern_timeout=60,
        intern_thinking_mode=True,
        intern_max_retries=3,
        output_dir=tmp_path / "out",
        log_dir=tmp_path / "logs",
        openai_api_key=key,
    )


def _inputs():
    taxonomy = TaxonomyResult(topic="World Models", roots=[TaxonomyNode(name="Latent dynamics", description="Learned dynamics.", paper_ids=["p1"])])
    cards = Cards(topic="World Models", cards=[PaperCard(paper_id="p1", title="Paper One", method="Latent dynamics model.")])
    verified = VerifiedSurvey(
        draft=SurveyDraft(topic="World Models", sections=[SurveySection(section_id="s0", claims=[Claim(claim_id="c0", sentence="Claim.", citations=["p1#0"])])]),
        summary={"supported": 1},
    )
    figures = FigureCollection(
        topic="World Models",
        figures=[FigureItem(figure_id="f1", paper_id="p1", image_path="figures/f1.png", caption="Architecture figure", selected=True)],
    )
    return taxonomy, cards, verified, figures


def test_build_overview_image_prompt_uses_target_artifacts() -> None:
    taxonomy, cards, verified, figures = _inputs()

    prompt = build_overview_image_prompt(
        topic="World Models",
        taxonomy=taxonomy,
        cards=cards,
        verified=verified,
        figures=figures,
    )

    assert "World Models" in prompt
    assert "Latent dynamics" in prompt
    assert "Paper One" in prompt
    assert "Architecture figure" in prompt
    assert "fake citations" in prompt


def test_overview_mock_generates_svg_and_prompt(tmp_path: Path) -> None:
    taxonomy, cards, verified, figures = _inputs()
    agent = OverviewImageAgent(
        output_dir=tmp_path / "out",
        force_mock=True,
        settings=_settings(tmp_path),
    )

    overview = agent.generate("World Models", taxonomy=taxonomy, cards=cards, verified=verified, figures=figures)

    assert overview.source == "mock"
    assert overview.image_path == "overview/overview.svg"
    assert (tmp_path / "out" / "overview" / "overview.svg").exists()
    assert (tmp_path / "out" / "overview" / "overview_prompt.txt").exists()


def test_overview_without_key_is_skipped_without_crashing(tmp_path: Path) -> None:
    taxonomy, cards, verified, figures = _inputs()
    agent = OverviewImageAgent(
        output_dir=tmp_path / "out",
        force_mock=False,
        settings=_settings(tmp_path, key=None),
    )

    overview = agent.generate("World Models", taxonomy=taxonomy, cards=cards, verified=verified, figures=figures)

    assert overview.source == "skipped"
    assert overview.image_path is None
    assert (tmp_path / "out" / "overview" / "overview_prompt.txt").exists()
