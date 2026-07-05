from __future__ import annotations

import base64
from pathlib import Path

from src.harness.agents.figures import FigureAgent
from src.harness.schemas import Discovery, PaperRef

PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


def _discovery(*papers: PaperRef) -> Discovery:
    return Discovery(topic="World Models", papers=list(papers))


def test_mock_figures_write_safe_svg_and_select(tmp_path: Path) -> None:
    discovery = _discovery(PaperRef(paper_id="p1", title="Paper 1"))
    figures = FigureAgent(tmp_path, force_mock=True).extract_and_select("World Models", discovery)

    assert len(figures.figures) == 3
    assert all(figure.selected for figure in figures.figures)
    assert figures.figures[0].image_path == "figures/figure_001.svg"
    assert (tmp_path / "figures" / "figure_001.svg").read_text(encoding="utf-8").startswith("<svg")


class FakeMinerU:
    def __init__(self, result=None, exc: Exception | None = None) -> None:
        self.result = result or {"ok": True, "markdown": ""}
        self.exc = exc
        self.calls: list[dict] = []

    def parse_url(self, args: dict) -> dict:
        self.calls.append(args)
        if self.exc:
            raise self.exc
        return self.result


def test_mineru_markdown_data_uri_is_saved_and_limited(tmp_path: Path) -> None:
    data_uri = "data:image/png;base64," + base64.b64encode(PNG_BYTES).decode("ascii")
    mineru = FakeMinerU({"ok": True, "markdown": f"## Method\n![Architecture]({data_uri})"})
    discovery = _discovery(
        PaperRef(paper_id="p1", source="arxiv", arxiv_id="1234.1", title="One"),
        PaperRef(paper_id="p2", source="arxiv", arxiv_id="1234.2", title="Two"),
    )

    figures = FigureAgent(
        tmp_path,
        mineru_client=mineru,
        max_papers=1,
    ).extract_and_select("World Models", discovery)

    assert len(mineru.calls) == 1
    assert mineru.calls[0]["url"] == "https://arxiv.org/pdf/1234.1"
    assert len(figures.figures) == 1
    assert figures.figures[0].source == "mineru"
    assert (tmp_path / figures.figures[0].image_path).read_bytes() == PNG_BYTES


class FakeSciverse:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def read_content(self, args: dict) -> dict:
        self.calls.append({"read_content": args})
        return {"ok": True, "text": "## Results\n![Framework](figures/framework.png)"}

    def get_resource(self, args: dict) -> dict:
        self.calls.append({"get_resource": args})
        return {"ok": True, "bytes": PNG_BYTES, "mime_type": "image/png"}


def test_sciverse_markdown_resource_is_downloaded(tmp_path: Path) -> None:
    sciverse = FakeSciverse()
    discovery = _discovery(PaperRef(paper_id="p1", source="sciverse", doc_id="doc-1", title="Paper"))

    figures = FigureAgent(tmp_path, sciverse_client=sciverse).extract_and_select("World Models", discovery)

    assert figures.figures and figures.figures[0].source == "sciverse"
    assert (tmp_path / figures.figures[0].image_path).read_bytes() == PNG_BYTES
    assert sciverse.calls[0]["read_content"]["doc_id"] == "doc-1"
    assert sciverse.calls[1]["get_resource"]["file_name"] == "figures/framework.png"


def test_figure_extraction_failure_is_non_blocking(tmp_path: Path) -> None:
    discovery = _discovery(PaperRef(paper_id="p1", source="arxiv", arxiv_id="1234.1", title="One"))
    figures = FigureAgent(
        tmp_path,
        mineru_client=FakeMinerU(exc=RuntimeError("mineru down")),
    ).extract_and_select("World Models", discovery)

    assert figures.figures == []
