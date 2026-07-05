"""Overview-image stage: the merged generate_research_figure skill wired into a
non-blocking pipeline stage. DI style, no network."""
from __future__ import annotations

import base64
import json
from pathlib import Path

from src.harness import config
from src.harness.agents.overview_image import generate_overview_image
from src.harness.config import Settings
from src.harness.pipeline import HarnessPipeline
from src.harness.render import render_html, render_markdown
from src.harness.schemas import (
    Cards,
    Discovery,
    FigureCollection,
    FigureItem,
    OverviewImage,
    PaperCard,
    SurveyDraft,
    TaxonomyNode,
    TaxonomyResult,
    VerifiedSurvey,
)

# 1x1 transparent PNG
PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


def _settings(tmp_path: Path, **over) -> Settings:
    base = dict(
        intern_api_base="b", intern_api_endpoint="/e", intern_api_key=None,
        intern_model="m", intern_timeout=1, intern_thinking_mode=False,
        intern_max_retries=1, output_dir=tmp_path, log_dir=tmp_path,
    )
    base.update(over)
    return Settings(**base)


def _taxonomy() -> TaxonomyResult:
    return TaxonomyResult(topic="World Models", roots=[
        TaxonomyNode(name="Model-Based RL", paper_ids=["a"]),
        TaxonomyNode(name="Video World Simulators", paper_ids=["b"]),
    ])


def _cards() -> Cards:
    return Cards(topic="World Models", cards=[
        PaperCard(paper_id="a", title="A", year=2020, core_idea="learns a latent world model"),
        PaperCard(paper_id="b", title="B", year=2024, core_idea="generative video simulator"),
    ])


class FakeImageClient:
    """Writes a real PNG at an artifact path and reports success."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        self.calls: list[dict] = []

    def generate_research_figure(self, args: dict) -> dict:
        self.calls.append(args)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        p = self.out_dir / "research-figure.png"
        p.write_bytes(PNG_BYTES)
        return {"ok": True, "artifact_path": str(p), "mime_type": "image/png",
                "bytes": len(PNG_BYTES), "model": "gpt-image-2", "response_model": "gpt-5.5"}


class AuthErrorClient:
    def generate_research_figure(self, args: dict) -> dict:
        return {"ok": False, "error_type": "AuthError", "message": "OPENAI_API_KEY is not configured."}


class BrokenClient:
    def generate_research_figure(self, args: dict) -> dict:
        raise RuntimeError("network down")


# --- generate_overview_image ----------------------------------------------


def test_mock_mode_writes_placeholder_svg(tmp_path) -> None:
    ov = generate_overview_image(
        "World Models", _taxonomy(), _cards(),
        settings=_settings(tmp_path), output_dir=tmp_path, force_mock=True,
    )
    assert ov.source == "mock"
    assert ov.image_path == "overview/overview.svg"
    svg = (tmp_path / "overview" / "overview.svg").read_text(encoding="utf-8")
    assert "World Models" in svg and "Model-Based RL" in svg  # taxonomy nodes rendered


def test_live_mode_with_fake_client_saves_png(tmp_path) -> None:
    fake = FakeImageClient(tmp_path / "overview")
    ov = generate_overview_image(
        "World Models", _taxonomy(), _cards(),
        settings=_settings(tmp_path, openai_api_key="k"), output_dir=tmp_path,
        force_mock=False, client=fake,
    )
    assert ov.source == "gpt-image-2"
    assert ov.image_path == "overview/overview.png"
    assert (tmp_path / "overview" / "overview.png").read_bytes() == PNG_BYTES
    # the survey structure was passed into the figure request
    assert fake.calls[0]["survey_topic"] == "World Models"
    assert "Model-Based RL" in fake.calls[0]["taxonomy_nodes"]


def test_no_key_is_skipped_not_fatal(tmp_path) -> None:
    ov = generate_overview_image(
        "World Models", _taxonomy(), _cards(),
        settings=_settings(tmp_path), output_dir=tmp_path, force_mock=False, client=AuthErrorClient(),
    )
    assert ov.source == "skipped" and ov.image_path is None


def test_no_key_without_client_is_skipped_not_fatal(tmp_path) -> None:
    ov = generate_overview_image(
        "World Models", _taxonomy(), _cards(),
        settings=_settings(tmp_path), output_dir=tmp_path, force_mock=False,
    )
    assert ov.source == "skipped" and ov.image_path is None


def test_client_error_is_failed_not_fatal(tmp_path) -> None:
    ov = generate_overview_image(
        "World Models", _taxonomy(), _cards(),
        settings=_settings(tmp_path), output_dir=tmp_path, force_mock=False, client=BrokenClient(),
    )
    assert ov.source == "failed" and ov.image_path is None  # never raises


def test_disabled_returns_disabled(tmp_path) -> None:
    ov = generate_overview_image(
        "World Models", _taxonomy(), _cards(),
        settings=_settings(tmp_path, enable_overview_image=False), output_dir=tmp_path, force_mock=True,
    )
    assert ov.source == "disabled" and ov.image_path is None


# --- render embedding ------------------------------------------------------


def _min_bundle():
    discovery = Discovery(topic="World Models", papers=[])
    verified = VerifiedSurvey(draft=SurveyDraft(topic="World Models", title="T", sections=[]))
    return discovery, Cards(topic="World Models"), _taxonomy(), verified, []


def test_render_html_embeds_overview_data_uri() -> None:
    discovery, cards, taxonomy, verified, evidences = _min_bundle()
    html = render_html(
        title="T", subtitle="", discovery=discovery, cards=cards, taxonomy=taxonomy,
        verified=verified, evidences=evidences,
        overview_data_uri="data:image/png;base64,AAAA", overview_caption="Overview cap",
    )
    assert "figure class='overview'" in html
    assert "data:image/png;base64,AAAA" in html
    assert "Overview cap" in html


def test_render_html_without_overview_has_no_figure() -> None:
    discovery, cards, taxonomy, verified, evidences = _min_bundle()
    html = render_html(
        title="T", subtitle="", discovery=discovery, cards=cards, taxonomy=taxonomy,
        verified=verified, evidences=evidences,
    )
    assert "figure class='overview'" not in html  # additive, absent by default


def test_render_outputs_selected_source_figures() -> None:
    discovery, cards, taxonomy, verified, evidences = _min_bundle()
    figures = FigureCollection(
        topic="World Models",
        figures=[
            FigureItem(
                figure_id="figure_001",
                paper_id="p1",
                image_path="figures/figure_001.png",
                caption="A source figure.",
                source="mineru",
                selected=True,
            )
        ],
    )

    html = render_html(
        title="T", subtitle="", discovery=discovery, cards=cards, taxonomy=taxonomy,
        verified=verified, evidences=evidences,
        figures=figures, figure_data_uris={"figure_001": "data:image/png;base64,AAAA"},
    )
    markdown = render_markdown(
        title="T", subtitle="", cards=cards, taxonomy=taxonomy,
        verified=verified, evidences=evidences, figures=figures,
        overview=OverviewImage(image_path="overview/overview.svg", caption="Overview cap"),
    )

    assert "Selected Source Figures" in html
    assert "data:image/png;base64,AAAA" in html
    assert "Selected Source Figures" in markdown
    assert "figures/figure_001.png" in markdown
    assert "overview/overview.svg" in markdown


def test_render_without_selected_figures_has_no_source_figure_section() -> None:
    discovery, cards, taxonomy, verified, evidences = _min_bundle()
    html = render_html(
        title="T", subtitle="", discovery=discovery, cards=cards, taxonomy=taxonomy,
        verified=verified, evidences=evidences,
    )

    assert "Selected Source Figures" not in html


# --- offline pipeline e2e --------------------------------------------------


def test_offline_pipeline_produces_and_embeds_overview(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setattr(config, "load_dotenv", lambda dotenv_path=None: True)
    for k in ["INTERN_S2_API_KEY", "INTERN_API_KEY", "INTERN_S2_API_KEYS", "SCIVERSE_API_TOKEN", "OPENAI_API_KEY"]:
        monkeypatch.delenv(k, raising=False)

    HarnessPipeline(offline=True).run_all("World Models")
    out = tmp_path / "out"
    ov = json.loads((out / "overview_image.json").read_text(encoding="utf-8"))
    assert ov["source"] == "mock" and ov["image_path"] == "overview/overview.svg"
    assert (out / "overview" / "overview.svg").exists()
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "figure class='overview'" in html and "data:image/svg+xml;base64," in html
