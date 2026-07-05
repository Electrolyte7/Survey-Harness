"""Stage 3a: build the Evidence Bank (deterministic).

The evidence bank is the anti-hallucination foundation: every row holds a
verbatim snippet plus provenance (paper_id, doc_id, chunk_id, section, offset,
page, score). All later LLM stages may only cite evidence_ids that live here.
"""
from __future__ import annotations

import logging
from typing import Any

from .schemas import Discovery, Evidence
from .sources import _truncate


def build_evidence_bank(
    discovery: Discovery,
    source: Any,
    top_k: int,
    max_full_papers: int,
    logger: logging.Logger | None = None,
) -> list[Evidence]:
    logger = logger or logging.getLogger("survey_harness")
    bank: list[Evidence] = []
    full = 0

    for i, paper in enumerate(discovery.papers):
        if i < max_full_papers:
            rows = source.evidence_for_paper(paper, top_k)
            if rows:
                bank.extend(rows)
                full += 1
                continue
        # Long tail (or a paper with no retrievable full text): abstract only.
        if paper.abstract:
            bank.append(
                Evidence(
                    evidence_id=f"{paper.paper_id}#0",
                    paper_id=paper.paper_id,
                    doc_id=paper.doc_id,
                    chunk_id="",
                    claim_type="problem",
                    evidence_text=_truncate(paper.abstract),
                    section="Abstract",
                    source_kind="abstract",
                    score=1.0,
                )
            )
        else:
            logger.warning(
                "No evidence for paper %r (no retrievable full text and no abstract); "
                "it will be absent from the survey.",
                paper.paper_id,
            )

    if len(discovery.papers) > max_full_papers:
        logger.info(
            "Full evidence gathered for %d papers; %d in the long tail get abstract-only.",
            full,
            len(discovery.papers) - max_full_papers,
        )
    logger.info("Evidence bank built: %d rows across %d papers.", len(bank), len(discovery.papers))
    return bank
