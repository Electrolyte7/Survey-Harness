from __future__ import annotations

from pathlib import Path
from typing import Any

from .citations import citation_to_bibtex, citation_to_csl, render_bibliography_markdown
from .schemas import CitationRecord


def export_bibliography_files(root: Path, citation_records: list[CitationRecord]) -> dict[str, str]:
    root.mkdir(parents=True, exist_ok=True)
    paths = {
        "references.json": root / "references.json",
        "references.bib": root / "references.bib",
        "references.csl.json": root / "references.csl.json",
    }
    _write_json(paths["references.json"], [record.model_dump() for record in citation_records])
    _write_text(paths["references.bib"], "\n\n".join(citation_to_bibtex(record) for record in citation_records) + ("\n" if citation_records else ""))
    _write_json(paths["references.csl.json"], [citation_to_csl(record) for record in citation_records])
    return {name: path.name for name, path in paths.items()}


def render_author_year_bibliography(citation_records: list[CitationRecord]) -> list[str]:
    return render_bibliography_markdown(citation_records)


def _write_json(path: Path, payload: list[dict[str, Any]]) -> None:
    import json

    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
