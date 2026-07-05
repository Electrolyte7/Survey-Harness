from __future__ import annotations

from pathlib import Path

from src.harness.agents.figures import FigureAgent
from src.harness.schemas import Cards, Discovery, Evidence, PaperCard, PaperRef, TaxonomyNode, TaxonomyResult


PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR"
    b"\x00\x00\x00\x01\x00\x00\x00\x01\x08\x04\x00\x00\x00\xb5\x1c\x0c\x02"
    b"\x00\x00\x00\x0bIDATx\xdac\xfc\xff\x1f\x00\x03\x03\x02\x00\xef\xbf\xa7\xdb"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)


class FakeSciverseFigureClient:
    def read_content(self, arguments):
        return {
            "ok": True,
            "text": (
                "# Representative Methods\n\n"
                "Fig. 1. World models framework architecture pipeline for latent planning.\n\n"
                "![](dt=2026-05-26/ht=14/framework.png)\n"
            ),
        }

    def get_resource(self, arguments):
        return {"ok": True, "bytes": PNG_BYTES, "mime_type": "image/png"}


def _bundle():
    discovery = Discovery(
        topic="World Models",
        papers=[
            PaperRef(
                paper_id="p1",
                title="World Model Architectures",
                abstract="A framework architecture and pipeline for learned dynamics.",
                doc_id="doc-1",
                source="sciverse",
            )
        ],
    )
    evidence = [
        Evidence(
            evidence_id="p1#0",
            paper_id="p1",
            claim_type="method",
            evidence_text="World models use framework architecture and pipeline designs.",
        )
    ]
    taxonomy = TaxonomyResult(topic="World Models", roots=[TaxonomyNode(name="Architectures", paper_ids=["p1"])])
    cards = Cards(topic="World Models", cards=[PaperCard(paper_id="p1", title="World Model Architectures", method="Architecture.")])
    return discovery, evidence, taxonomy, cards


def test_figure_agent_mock_generates_selected_safe_svgs(tmp_path: Path) -> None:
    discovery, evidence, taxonomy, cards = _bundle()
    agent = FigureAgent(output_dir=tmp_path, force_mock=True)

    figures = agent.extract_and_select("World Models", discovery, evidence, taxonomy, cards)

    assert len(figures.figures) == 3
    assert any(figure.selected for figure in figures.figures)
    assert (tmp_path / "figures" / "mock_figure_001.svg").exists()


def test_figure_agent_extracts_sciverse_markdown_resource(tmp_path: Path) -> None:
    discovery, evidence, taxonomy, cards = _bundle()
    agent = FigureAgent(
        output_dir=tmp_path,
        force_mock=False,
        sciverse_client=FakeSciverseFigureClient(),
    )

    figures = agent.extract_and_select("World Models", discovery, evidence, taxonomy, cards)

    assert figures.figures
    assert figures.figures[0].source == "sciverse"
    assert figures.figures[0].image_path == "figures/figure_001.png"
    assert figures.figures[0].relevance_score > 0
    assert (tmp_path / "figures" / "figure_001.png").read_bytes() == PNG_BYTES
