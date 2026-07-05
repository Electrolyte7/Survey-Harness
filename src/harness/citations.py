from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .schemas import Evidence


@dataclass(frozen=True)
class CitationMap:
    number_by_evidence_id: dict[str, int]
    evidence_id_by_number: dict[int, str]


def build_citation_map(evidences: Iterable[Evidence]) -> CitationMap:
    number_by_evidence_id: dict[str, int] = {}
    evidence_id_by_number: dict[int, str] = {}
    for index, evidence in enumerate(evidences, start=1):
        number_by_evidence_id[evidence.evidence_id] = index
        evidence_id_by_number[index] = evidence.evidence_id
    return CitationMap(
        number_by_evidence_id=number_by_evidence_id,
        evidence_id_by_number=evidence_id_by_number,
    )


def citation_map_markdown(citation_map: CitationMap) -> str:
    lines = ["## Appendix: citation map", ""]
    for number, evidence_id in citation_map.evidence_id_by_number.items():
        lines.append(f"- [{number}] `{evidence_id}`")
    return "\n".join(lines) + "\n"
