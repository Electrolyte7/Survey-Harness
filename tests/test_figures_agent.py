from __future__ import annotations

import base64
from pathlib import Path

from src.harness.agents.figures import FigureAgent
from src.harness.schemas import (
    ChallengeItem,
    EvidenceChunk,
    EvidenceLedger,
    FigureItem,
    MethodComparisonItem,
    Paper,
    PaperCollection,
    SynthesisOutput,
    TaxonomyCategory,
)

PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/p9sAAAAASUVORK5CYII="
)


class FakeSciverseClient:
    def __init__(self, markdown: str, resource: dict[str, object] | None = None) -> None:
        self.markdown = markdown
        self.resource = resource or {"ok": True, "bytes": PNG_BYTES, "mime_type": "image/jpeg"}
        self.calls: list[dict[str, object]] = []

    def read_content(self, arguments):
        self.calls.append({"method": "read_content", "arguments": arguments})
        return {"ok": True, "text": self.markdown}

    def get_resource(self, arguments):
        self.calls.append({"method": "get_resource", "arguments": arguments})
        return self.resource


def _papers() -> PaperCollection:
    return PaperCollection(
        topic="World Models",
        papers=[
            Paper(
                paper_id="paper_001",
                title="World Models Taxonomy",
                abstract="A taxonomy and overview of world model methods.",
                source="mock",
            ),
            Paper(
                paper_id="paper_002",
                title="World Model Architectures",
                abstract="A framework architecture and pipeline for learned dynamics.",
                source="mock",
            ),
            Paper(
                paper_id="paper_003",
                title="World Model Benchmarks",
                abstract="Benchmark results and evaluation comparison.",
                source="mock",
            ),
        ],
    )


def _evidence() -> EvidenceLedger:
    return EvidenceLedger(
        topic="World Models",
        evidence=[
            EvidenceChunk(evidence_id="evidence_001", paper_id="paper_001", title="A", text="Taxonomy evidence."),
            EvidenceChunk(evidence_id="evidence_002", paper_id="paper_002", title="B", text="Architecture evidence."),
            EvidenceChunk(evidence_id="evidence_003", paper_id="paper_003", title="C", text="Benchmark evidence."),
        ],
    )


def _synthesis() -> SynthesisOutput:
    return SynthesisOutput(
        topic="World Models",
        taxonomy=[
            TaxonomyCategory(
                name="World Model Taxonomy",
                description="Taxonomy.",
                representative_paper_ids=["paper_001"],
                evidence_ids=["evidence_001"],
            )
        ],
        method_comparison=[
            MethodComparisonItem(
                method="Architectures",
                core_idea="Architecture comparison.",
                representative_paper_ids=["paper_002"],
                evidence_ids=["evidence_002"],
            ),
            MethodComparisonItem(
                method="Benchmarks",
                core_idea="Benchmark results.",
                representative_paper_ids=["paper_003"],
                evidence_ids=["evidence_003"],
            ),
        ],
        open_challenges=[
            ChallengeItem(
                challenge="Evaluation shift",
                description="Challenge.",
                evidence_ids=["evidence_003"],
            )
        ],
        section_plan=[],
    )


def test_mock_mode_generates_figures(tmp_path: Path) -> None:
    agent = FigureAgent(tmp_path, force_mock=True)

    collection = agent.extract_and_select("World Models", _papers(), _evidence(), _synthesis())

    assert collection.figures
    assert any(figure.selected for figure in collection.figures)
    assert (tmp_path / "figures" / "mock_figure_001.svg").exists()
    assert all(figure.source == "mock" for figure in collection.figures)


def test_relevance_scoring_prioritizes_framework_caption(tmp_path: Path) -> None:
    agent = FigureAgent(tmp_path)
    figures = [
        FigureItem(
            figure_id="figure_001",
            paper_id="paper_002",
            image_path="figures/a.png",
            caption="Example output.",
        ),
        FigureItem(
            figure_id="figure_002",
            paper_id="paper_002",
            image_path="figures/b.png",
            caption="World models framework architecture pipeline overview.",
        ),
    ]

    collection = agent.select_figures("World Models", _papers(), _evidence(), _synthesis(), figures)
    by_id = {figure.figure_id: figure for figure in collection.figures}

    assert by_id["figure_002"].relevance_score > by_id["figure_001"].relevance_score
    assert by_id["figure_002"].selected is True


def test_selection_keeps_at_most_one_figure_per_section(tmp_path: Path) -> None:
    agent = FigureAgent(tmp_path)
    figures = [
        FigureItem(
            figure_id="figure_001",
            paper_id="paper_002",
            image_path="figures/a.png",
            caption="World models framework architecture pipeline overview.",
        ),
        FigureItem(
            figure_id="figure_002",
            paper_id="paper_002",
            image_path="figures/b.png",
            caption="World models model architecture framework diagram.",
        ),
        FigureItem(
            figure_id="figure_003",
            paper_id="paper_003",
            image_path="figures/c.png",
            caption="World models benchmark evaluation comparison results.",
        ),
    ]

    collection = agent.select_figures("World Models", _papers(), _evidence(), _synthesis(), figures)
    selected_sections = [figure.selected_for_section for figure in collection.figures if figure.selected]

    assert selected_sections.count("Representative Methods") == 1
    assert selected_sections.count("Method Comparison") == 1


def test_empty_caption_is_not_selected(tmp_path: Path) -> None:
    agent = FigureAgent(tmp_path)

    collection = agent.select_figures(
        "World Models",
        _papers(),
        _evidence(),
        _synthesis(),
        [
            FigureItem(
                figure_id="figure_001",
                paper_id="paper_002",
                image_path="figures/a.png",
                caption="",
                metadata={"text": "World models framework architecture pipeline overview."},
            )
        ],
    )

    assert collection.figures[0].selected is False


def test_duplicate_caption_is_deduped(tmp_path: Path) -> None:
    agent = FigureAgent(tmp_path)
    caption = "World models framework architecture pipeline overview."

    collection = agent.select_figures(
        "World Models",
        _papers(),
        _evidence(),
        _synthesis(),
        [
            FigureItem(figure_id="figure_001", paper_id="paper_002", image_path="figures/a.png", caption=caption),
            FigureItem(figure_id="figure_002", paper_id="paper_002", image_path="figures/b.png", caption=caption),
        ],
    )

    assert len(collection.figures) == 1
    assert collection.figures[0].figure_id == "figure_001"


def test_no_mineru_input_returns_empty_collection(tmp_path: Path) -> None:
    agent = FigureAgent(tmp_path, force_mock=False)

    collection = agent.extract_and_select("World Models", _papers(), _evidence(), _synthesis())

    assert collection.figures == []


def test_recursive_mineru_result_extraction(tmp_path: Path) -> None:
    source_image = tmp_path / "source.png"
    source_image.write_bytes(PNG_BYTES)
    papers = PaperCollection(
        topic="World Models",
        papers=[
            Paper(
                paper_id="paper_002",
                title="World Model Architectures",
                abstract="A framework architecture and pipeline.",
                source="sciverse",
                metadata={
                    "mineru_result": {
                        "pages": [
                            {
                                "page": 3,
                                "blocks": [
                                    {
                                        "type": "figure",
                                        "image_path": str(source_image),
                                        "caption": "World models framework architecture pipeline overview.",
                                        "section_title": "Representative Methods",
                                        "surrounding_text": "Architecture and method pipeline.",
                                    }
                                ],
                            }
                        ]
                    }
                },
            )
        ],
    )

    collection = FigureAgent(tmp_path, force_mock=False).extract_and_select(
        "World Models",
        papers,
        _evidence(),
        _synthesis(),
    )

    assert collection.figures
    assert collection.figures[0].source == "mineru"
    assert collection.figures[0].selected is True
    assert (tmp_path / collection.figures[0].image_path).exists()


def test_sciverse_doc_id_markdown_resource_generates_live_figure(tmp_path: Path) -> None:
    papers = PaperCollection(
        topic="World Models",
        papers=[
            Paper(
                paper_id="paper_002",
                title="World Model Architectures",
                abstract="A framework architecture and pipeline for learned dynamics.",
                source="sciverse",
                metadata={"raw": {"doc_id": "doc-1"}},
            )
        ],
    )
    markdown = """# Representative Methods

The architecture is shown in Fig. 1. World models framework architecture pipeline overview.

![](dt=2026-05-26/ht=14/framework.jpg)
"""
    client = FakeSciverseClient(markdown)

    collection = FigureAgent(tmp_path, force_mock=False, sciverse_client=client).extract_and_select(
        "World Models",
        papers,
        _evidence(),
        _synthesis(),
    )

    assert collection.figures
    figure = collection.figures[0]
    assert figure.source == "sciverse"
    assert figure.selected is True
    assert figure.caption
    assert figure.metadata["doc_id"] == "doc-1"
    assert figure.metadata["resource_name"] == "dt=2026-05-26/ht=14/framework.jpg"
    assert (tmp_path / figure.image_path).exists()
    assert any(call["method"] == "read_content" for call in client.calls)
    assert any(call["method"] == "get_resource" for call in client.calls)


def test_sciverse_empty_alt_uses_context_caption(tmp_path: Path) -> None:
    papers = PaperCollection(
        topic="World Models",
        papers=[
            Paper(
                paper_id="paper_002",
                title="World Model Architectures",
                abstract="A framework architecture and pipeline for learned dynamics.",
                source="sciverse",
                metadata={"raw": {"doc_id": "doc-1"}},
            )
        ],
    )
    markdown = """# Representative Methods

As illustrated in Fig. 1, the framework architecture connects latent model updates, planning, and action selection.

![](dt=2026-05-26/ht=14/architecture.jpg)
"""

    collection = FigureAgent(
        tmp_path,
        force_mock=False,
        sciverse_client=FakeSciverseClient(markdown),
    ).extract_and_select("World Models", papers, _evidence(), _synthesis())

    assert "Fig. 1" in collection.figures[0].caption
    assert "framework architecture" in collection.figures[0].caption


def test_sciverse_resource_failure_skips_candidate(tmp_path: Path) -> None:
    papers = PaperCollection(
        topic="World Models",
        papers=[
            Paper(
                paper_id="paper_002",
                title="World Model Architectures",
                abstract="A framework architecture and pipeline.",
                source="sciverse",
                metadata={"raw": {"doc_id": "doc-1"}},
            )
        ],
    )
    client = FakeSciverseClient(
        "Fig. 1. World models framework architecture pipeline overview.\n\n![](dt=2026-05-26/ht=14/missing.jpg)",
        resource={"ok": False, "message": "missing"},
    )

    collection = FigureAgent(tmp_path, force_mock=False, sciverse_client=client).extract_and_select(
        "World Models",
        papers,
        _evidence(),
        _synthesis(),
    )

    assert collection.figures == []


def test_sciverse_svg_resource_is_not_saved(tmp_path: Path) -> None:
    papers = PaperCollection(
        topic="World Models",
        papers=[
            Paper(
                paper_id="paper_002",
                title="World Model Architectures",
                abstract="A framework architecture and pipeline.",
                source="sciverse",
                metadata={"raw": {"doc_id": "doc-1"}},
            )
        ],
    )
    client = FakeSciverseClient(
        "Fig. 1. World models framework architecture pipeline overview.\n\n![](dt=2026-05-26/ht=14/unsafe.svg)",
        resource={"ok": True, "bytes": b"<svg><script>alert(1)</script></svg>", "mime_type": "image/svg+xml"},
    )

    collection = FigureAgent(tmp_path, force_mock=False, sciverse_client=client).extract_and_select(
        "World Models",
        papers,
        _evidence(),
        _synthesis(),
    )

    assert collection.figures == []
