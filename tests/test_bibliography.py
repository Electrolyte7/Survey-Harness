from __future__ import annotations

from pathlib import Path

from src.harness.bibliography import export_bibliography_files
from src.harness.citations import build_citation_bundle
from src.harness.schemas import EvidenceCard


def test_export_bibliography_files_writes_all_formats(tmp_path: Path) -> None:
    card = EvidenceCard(
        evidence_id="E001",
        source_id="source-a",
        title="Survey Harness Design",
        quote="Quote",
        summary="Summary",
        query="test query",
        source_url="https://example.com/paper",
        authors=["Ada Lovelace"],
        year=2024,
        venue="Journal of Survey Harnesses",
        doi="10.1234/example.3",
        citation_key="lovelace2024",
        tags=["test"],
    )

    citation_records, _ = build_citation_bundle([card])
    exported = export_bibliography_files(tmp_path, citation_records)

    assert exported == {
        "references.json": "references.json",
        "references.bib": "references.bib",
        "references.csl.json": "references.csl.json",
    }
    assert (tmp_path / "references.json").exists()
    assert (tmp_path / "references.bib").read_text(encoding="utf-8").startswith("@article{lovelace2024")
    assert "\"id\": \"lovelace2024\"" in (tmp_path / "references.csl.json").read_text(encoding="utf-8")
