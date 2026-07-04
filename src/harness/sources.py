"""Paper sources: where discovery + evidence come from.

Two interchangeable implementations expose the same duck-typed interface so the
pipeline stays agnostic:

    search_papers(queries, limit)        -> list[PaperRef]
    evidence_for_paper(paper, top_k)     -> list[Evidence]

- ``SciverseSource`` calls the live Sciverse REST API (via the in-repo
  ``SciverseClient``) deterministically, so every evidence row carries real
  provenance (doc_id, chunk_id, byte offset, page, score).
- ``FixtureSource`` reads a bundled JSON dataset so the whole pipeline runs
  offline (no keys) and tests are deterministic.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from .schemas import Evidence, PaperRef
from .skills.adapters.sciverse import SciverseClient

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "world_models.json"

MAX_EVIDENCE_CHARS = 800

# Claim-type -> a natural-language seed appended to the paper title for
# semantic retrieval. Kept compact to bound the number of live API calls.
CLAIM_TYPE_QUERIES: list[tuple[str, str]] = [
    ("method", "proposed method and core idea"),
    ("architecture", "model architecture and components"),
    ("result", "main experimental results and benchmarks"),
    ("limitation", "limitations and failure cases"),
]


def make_paper_id(authors: list[str], year: int | None, title: str) -> str:
    surname = ""
    if authors:
        first = (authors[0] or "").strip()
        if first:
            surname = first.split()[-1]
    surname = re.sub(r"[^a-z0-9]", "", surname.lower()) or "paper"
    yr = str(year) if year else "nd"
    words = re.sub(r"[^a-z0-9\s-]", "", title.lower()).split()[:4]
    slug = "-".join(words)
    base = f"{surname}{yr}-{slug}".strip("-")
    return base or f"{surname}{yr}"


def _truncate(text: str) -> str:
    text = (text or "").strip()
    return text if len(text) <= MAX_EVIDENCE_CHARS else text[:MAX_EVIDENCE_CHARS].rstrip() + " …"


# ---------------------------------------------------------------------------
# Offline fixture source
# ---------------------------------------------------------------------------


class FixtureSource:
    def __init__(self, fixture_path: Path | None = None) -> None:
        path = fixture_path or FIXTURE_PATH
        self.data = json.loads(Path(path).read_text(encoding="utf-8"))
        self._papers = self.data.get("papers", [])

    def search_papers(self, queries: list[str], limit: int) -> list[PaperRef]:
        refs: list[PaperRef] = []
        for p in self._papers[:limit]:
            refs.append(
                PaperRef(
                    paper_id=p["paper_id"],
                    title=p.get("title", ""),
                    authors=p.get("authors", []),
                    year=p.get("year"),
                    venue=p.get("venue", ""),
                    doi=p.get("doi", ""),
                    doc_id=p.get("doc_id", ""),
                    unique_id=p.get("unique_id", p.get("doc_id", "")),
                    url=p.get("url", ""),
                    abstract=p.get("abstract", ""),
                    source="fixture",
                    matched_queries=list(queries),
                    score=float(len(queries)),
                )
            )
        return refs

    def evidence_for_paper(self, paper: PaperRef, top_k: int) -> list[Evidence]:
        raw = next((p for p in self._papers if p["paper_id"] == paper.paper_id), None)
        if raw is None:
            return []
        evidence: list[Evidence] = []
        for i, ev in enumerate(raw.get("evidence", [])):
            evidence.append(
                Evidence(
                    evidence_id=f"{paper.paper_id}#{i}",
                    paper_id=paper.paper_id,
                    doc_id=paper.doc_id,
                    chunk_id=f"{paper.doc_id}:{i}",
                    claim_type=ev.get("claim_type", "method"),
                    evidence_text=_truncate(ev.get("text", "")),
                    section=ev.get("section", ""),
                    source_kind=ev.get("source_kind", "unknown"),
                    score=1.0,
                )
            )
        return evidence


# ---------------------------------------------------------------------------
# Live Sciverse source
# ---------------------------------------------------------------------------


class SciverseSource:
    def __init__(self, client: SciverseClient, logger: logging.Logger | None = None) -> None:
        self.client = client
        self.logger = logger or logging.getLogger("survey_harness")

    def search_papers(self, queries: list[str], limit: int) -> list[PaperRef]:
        by_key: dict[str, PaperRef] = {}
        page_size = max(1, min(limit, 50))
        for query in queries:
            res = self.client.search_papers({"query": query, "page_size": page_size})
            if not res.get("ok"):
                self.logger.warning("Sciverse search failed for %r: %s", query, res.get("message"))
                continue
            for meta in res.get("results", []):
                ref = self._to_paper_ref(meta, query)
                key = ref.doc_id or ref.unique_id or ref.title.lower()
                if not key:
                    continue
                if key in by_key:
                    if query not in by_key[key].matched_queries:
                        by_key[key].matched_queries.append(query)
                        by_key[key].score = float(len(by_key[key].matched_queries))
                else:
                    by_key[key] = ref
        return list(by_key.values())

    def _to_paper_ref(self, meta: dict[str, Any], query: str) -> PaperRef:
        authors = [a.get("name", "") for a in (meta.get("author") or []) if a.get("name")]
        year = meta.get("publication_published_year")
        title = meta.get("title", "")
        doi = meta.get("doi") or ""
        return PaperRef(
            paper_id=make_paper_id(authors, year, title),
            title=title,
            authors=authors,
            year=year,
            venue=meta.get("publication_venue_name_unified") or "",
            doi=doi,
            doc_id=meta.get("doc_id") or "",
            unique_id=meta.get("unique_id") or "",
            url=f"https://doi.org/{doi}" if doi else "",
            abstract=meta.get("abstract") or "",
            source="sciverse",
            matched_queries=[query],
            score=1.0,
        )

    def evidence_for_paper(self, paper: PaperRef, top_k: int) -> list[Evidence]:
        rows: list[dict[str, Any]] = []

        # 1. The abstract is always real, checkable evidence with provenance.
        if paper.abstract:
            rows.append(
                {
                    "claim_type": "problem",
                    "evidence_text": _truncate(paper.abstract),
                    "section": "Abstract",
                    "source_kind": "abstract",
                    "score": 1.0,
                }
            )

        # 2. If full text is available, pull the opening region (offset 0).
        if paper.doc_id:
            rc = self.client.read_content({"doc_id": paper.doc_id, "offset": 0, "limit": 2400})
            if rc.get("ok") and rc.get("text"):
                rows.append(
                    {
                        "claim_type": "problem",
                        "evidence_text": _truncate(rc["text"]),
                        "section": "Full text (start)",
                        "source_kind": "main",
                        "offset": 0,
                        "score": 0.9,
                    }
                )

            # 3. Claim-type-seeded semantic retrieval, attributed by doc_id.
            for claim_type, seed in CLAIM_TYPE_QUERIES:
                res = self.client.semantic_search(
                    {"query": f"{paper.title} {seed}", "top_k": top_k, "mode": "balanced"}
                )
                if not res.get("ok"):
                    continue
                for hit in res.get("hits", []):
                    if hit.get("doc_id") != paper.doc_id:
                        continue  # keep provenance honest: only same-paper chunks
                    text = hit.get("chunk") or hit.get("abstract") or ""
                    if not text.strip():
                        continue
                    rows.append(
                        {
                            "claim_type": claim_type,
                            "evidence_text": _truncate(text),
                            "chunk_id": hit.get("chunk_id", ""),
                            "section": "",
                            "source_kind": hit.get("source_type") or "main",
                            "offset": hit.get("offset"),
                            "page": hit.get("page_no"),
                            # `or 0.0` (not a get default) so a present-but-null
                            # score from the API doesn't crash float(None).
                            "score": float(hit.get("score") or 0.0),
                        }
                    )
                    break  # top hit per claim type is enough

        return self._finalize(paper, rows)

    def _finalize(self, paper: PaperRef, rows: list[dict[str, Any]]) -> list[Evidence]:
        evidence: list[Evidence] = []
        seen_text: set[str] = set()
        for row in rows:
            text = row.get("evidence_text", "")
            # Dedup on the FULL text: two distinct chunks that share a long
            # boilerplate prefix must both survive with their own provenance.
            if not text or text in seen_text:
                continue
            seen_text.add(text)
            evidence.append(
                Evidence(
                    evidence_id=f"{paper.paper_id}#{len(evidence)}",
                    paper_id=paper.paper_id,
                    doc_id=paper.doc_id,
                    chunk_id=row.get("chunk_id", ""),
                    claim_type=row.get("claim_type", "method"),
                    evidence_text=text,
                    section=row.get("section", ""),
                    page=row.get("page"),
                    offset=row.get("offset"),
                    source_kind=row.get("source_kind", "unknown"),
                    score=row.get("score", 0.0),
                )
            )
        return evidence


def build_paper_source(
    settings: Any,
    *,
    offline: bool,
    session: Any | None = None,
    logger: logging.Logger | None = None,
) -> FixtureSource | SciverseSource:
    """Pick the source. Offline (or missing token) -> fixture; else live Sciverse."""
    if offline or not getattr(settings, "sciverse_api_token", None):
        return FixtureSource()
    client = SciverseClient(
        base_url=getattr(settings, "sciverse_api_base", None),
        token=settings.sciverse_api_token,
        session=session,
    )
    return SciverseSource(client, logger=logger)
