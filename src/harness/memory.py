from __future__ import annotations

from pathlib import Path
from typing import Any

from .citations import render_bibliography_markdown
from .retrieval_index import LocalRetrievalIndex
from .schemas import CitationRecord, EvidenceCard, PlanOutput, SectionDraft, SurveyDraft


class SurveyMemoryStore:
    def __init__(self, root: Path, top_k: int = 5, model_id: str = "hash-tfidf-v1") -> None:
        self.root = root
        self.top_k = top_k
        self.index = LocalRetrievalIndex(root=root, model_id=model_id)

    def search(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        return self.index.search(query, top_k=top_k or self.top_k)

    def context_payload(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        return self.search(query, top_k=top_k)

    def context_text(self, query: str, top_k: int | None = None) -> str:
        hits = self.search(query, top_k=top_k)
        if not hits:
            return ""
        lines = ["Relevant prior runs and memory:"]
        for hit in hits:
            metadata = hit.get("metadata") if isinstance(hit.get("metadata"), dict) else {}
            kind = str(metadata.get("kind") or "run")
            topic = str(metadata.get("topic") or metadata.get("normalized_topic") or hit.get("record_id") or "memory")
            lines.append(f"- {kind}: {topic} — {self._shorten(str(hit.get('text') or ''))}")
        return "\n".join(lines)

    def _remember_record(
        self,
        *,
        run_id: str,
        scope: str,
        record_id: str,
        text: str,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        full_record_id = f"{run_id}:{scope}:{record_id}"
        record = self.index.upsert(
            full_record_id,
            text,
            metadata={
                **metadata,
                "kind": scope,
                "run_id": run_id,
            },
        )
        return {"record_id": record.record_id, "content_hash": record.content_hash, "model_id": record.model_id}

    def remember_plan(
        self,
        *,
        run_id: str,
        plan: PlanOutput,
        context_hits: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        text = self._plan_text(plan, context_hits or [])
        return self._remember_record(
            run_id=run_id,
            scope="plan",
            record_id="plan",
            text=text,
            metadata={
                "topic": plan.topic,
                "normalized_topic": plan.normalized_topic or plan.topic,
                "search_queries": plan.search_queries,
                "outline": plan.outline,
                "writing_constraints": plan.writing_constraints,
                "context_hits": len(context_hits or []),
            },
        )

    def remember_evidence_bank(
        self,
        *,
        run_id: str,
        plan: PlanOutput,
        evidence_cards: list[EvidenceCard],
    ) -> dict[str, Any]:
        text = "\n".join(
            [
                f"Evidence bank for {plan.normalized_topic or plan.topic}",
                f"Evidence cards: {len(evidence_cards)}",
                *[f"- {card.evidence_id}: {card.title} :: {self._shorten(card.quote)}" for card in evidence_cards[: self.top_k]],
            ]
        )
        return self._remember_record(
            run_id=run_id,
            scope="evidence_bank",
            record_id="bank",
            text=text,
            metadata={
                "topic": plan.topic,
                "normalized_topic": plan.normalized_topic or plan.topic,
                "evidence_count": len(evidence_cards),
            },
        )

    def remember_paper_cards(
        self,
        *,
        run_id: str,
        plan: PlanOutput,
        retrieval_results: list[Any],
    ) -> dict[str, Any]:
        hits = [hit for result in retrieval_results for hit in getattr(result, "hits", [])[: self.top_k]]
        text = "\n".join(
            [
                f"Paper cards for {plan.normalized_topic or plan.topic}",
                f"Retrieval batches: {len(retrieval_results)}",
                f"Top hits: {len(hits)}",
                *[
                    f"- {getattr(hit, 'source_id', '') or getattr(hit, 'doc_id', '')}: {getattr(hit, 'title', '')} :: {self._shorten(getattr(hit, 'snippet', ''))}"
                    for hit in hits
                ],
            ]
        )
        return self._remember_record(
            run_id=run_id,
            scope="paper_cards",
            record_id="cards",
            text=text,
            metadata={
                "topic": plan.topic,
                "normalized_topic": plan.normalized_topic or plan.topic,
                "retrieval_batches": len(retrieval_results),
                "hit_count": len(hits),
            },
        )

    def remember_concept_graph(
        self,
        *,
        run_id: str,
        plan: PlanOutput,
        section_plans: list[Any],
    ) -> dict[str, Any]:
        text = "\n".join(
            [
                f"Concept graph for {plan.normalized_topic or plan.topic}",
                *[f"- {getattr(section, 'title', '')}: {getattr(section, 'purpose', '')}" for section in section_plans],
            ]
        )
        return self._remember_record(
            run_id=run_id,
            scope="concept_graph",
            record_id="graph",
            text=text,
            metadata={
                "topic": plan.topic,
                "normalized_topic": plan.normalized_topic or plan.topic,
                "section_count": len(section_plans),
            },
        )

    def remember_section_trail(
        self,
        *,
        run_id: str,
        plan: PlanOutput,
        section_drafts: list[SectionDraft],
        audit_findings: list[Any],
    ) -> dict[str, Any]:
        text = "\n".join(
            [
                f"Section trail for {plan.normalized_topic or plan.topic}",
                f"Sections: {len(section_drafts)}",
                f"Audit findings: {len(audit_findings)}",
                *[f"- {draft.section_id}: {draft.title} ({len(draft.claims)} claims)" for draft in section_drafts],
            ]
        )
        return self._remember_record(
            run_id=run_id,
            scope="section_trail",
            record_id="trail",
            text=text,
            metadata={
                "topic": plan.topic,
                "normalized_topic": plan.normalized_topic or plan.topic,
                "section_count": len(section_drafts),
                "audit_count": len(audit_findings),
            },
        )

    def remember_survey(
        self,
        *,
        run_id: str,
        plan: PlanOutput,
        survey_draft: SurveyDraft,
        section_drafts: list[SectionDraft],
        evidence_cards: list[EvidenceCard],
        citation_records: list[CitationRecord],
        context_hits: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        records_to_store: list[tuple[str, str, dict[str, Any]]] = []
        records_to_store.append(
            (
                "survey",
                self._survey_text(plan, survey_draft, section_drafts, evidence_cards, citation_records, context_hits or []),
                {
                    "kind": "survey",
                    "topic": plan.topic,
                    "normalized_topic": plan.normalized_topic or plan.topic,
                    "section_count": len(section_drafts),
                    "evidence_count": len(evidence_cards),
                    "citation_count": len(citation_records),
                    "context_hits": len(context_hits or []),
                },
            )
        )
        records_to_store.append(
            (
                "citations",
                "\n".join(render_bibliography_markdown(citation_records)),
                {
                    "kind": "citations",
                    "topic": plan.topic,
                    "citation_count": len(citation_records),
                },
            )
        )
        for draft in section_drafts:
            records_to_store.append(
                (
                    f"section:{draft.section_id}",
                    self._section_text(plan, draft),
                    {
                        "kind": "section",
                        "topic": plan.topic,
                        "normalized_topic": plan.normalized_topic or plan.topic,
                        "section_id": draft.section_id,
                        "section_title": draft.title,
                        "claim_count": len(draft.claims),
                        "paragraph_count": len(draft.paragraphs),
                    },
                )
            )
        for card in evidence_cards:
            records_to_store.append(
                (
                    f"evidence:{card.evidence_id}",
                    self._evidence_text(plan, card),
                    {
                        "kind": "evidence",
                        "topic": plan.topic,
                        "normalized_topic": plan.normalized_topic or plan.topic,
                        "evidence_id": card.evidence_id,
                        "source_id": card.source_id,
                        "citation_key": card.citation_key,
                        "source_kind": card.source_kind,
                    },
                )
            )

        stored: list[dict[str, Any]] = []
        for record_id, text, metadata in records_to_store:
            record = self._remember_record(run_id=run_id, scope="survey", record_id=record_id, text=text, metadata=metadata)
            stored.append(record)

        return {
            "run_id": run_id,
            "stored_records": stored,
            "stored_count": len(stored),
            "snapshot": self.index.as_dict(),
        }

    def snapshot(self) -> dict[str, Any]:
        return self.index.as_dict()

    def _plan_text(self, plan: PlanOutput, context_hits: list[dict[str, Any]]) -> str:
        lines = [
            f"Plan for {plan.normalized_topic or plan.topic}",
            f"Queries: {', '.join(plan.search_queries) or 'none'}",
            f"Outline: {', '.join(plan.outline) or 'none'}",
            f"Constraints: {'; '.join(plan.writing_constraints) or 'none'}",
        ]
        if context_hits:
            lines.append("Prior memory:")
            for hit in context_hits[: self.top_k]:
                metadata = hit.get("metadata") if isinstance(hit.get("metadata"), dict) else {}
                lines.append(
                    f"- {metadata.get('kind', 'run')} {metadata.get('topic') or metadata.get('normalized_topic') or hit.get('record_id')}: {self._shorten(str(hit.get('text') or ''))}"
                )
        return "\n".join(lines)

    def _survey_text(
        self,
        plan: PlanOutput,
        survey_draft: SurveyDraft,
        section_drafts: list[SectionDraft],
        evidence_cards: list[EvidenceCard],
        citation_records: list[CitationRecord],
        context_hits: list[dict[str, Any]],
    ) -> str:
        lines = [
            f"Survey for {plan.normalized_topic or plan.topic}",
            f"Abstract: {survey_draft.abstract}",
            f"Keywords: {', '.join(survey_draft.keywords) or 'none'}",
            f"Sections: {', '.join(draft.title for draft in section_drafts) or 'none'}",
            f"Evidence cards: {len(evidence_cards)}",
            f"Citations: {len(citation_records)}",
        ]
        if context_hits:
            lines.append("Prior memory:")
            for hit in context_hits[: self.top_k]:
                metadata = hit.get("metadata") if isinstance(hit.get("metadata"), dict) else {}
                lines.append(
                    f"- {metadata.get('kind', 'run')} {metadata.get('topic') or metadata.get('normalized_topic') or hit.get('record_id')}: {self._shorten(str(hit.get('text') or ''))}"
                )
        return "\n".join(lines)

    def _section_text(self, plan: PlanOutput, draft: SectionDraft) -> str:
        return "\n".join(
            [
                f"Section {draft.section_id} — {draft.title}",
                f"Topic: {plan.normalized_topic or plan.topic}",
                f"Summary: {draft.summary}",
                f"Claims: {len(draft.claims)}",
                f"Paragraphs: {len(draft.paragraphs)}",
                "Paragraph text:",
                *[paragraph.text for paragraph in draft.paragraphs],
            ]
        )

    def _evidence_text(self, plan: PlanOutput, card: EvidenceCard) -> str:
        return "\n".join(
            [
                f"Evidence {card.evidence_id} — {card.title}",
                f"Topic: {plan.normalized_topic or plan.topic}",
                f"Summary: {card.summary}",
                f"Quote: {card.quote}",
                f"Citation: {card.citation_key or 'n/a'}",
            ]
        )

    @staticmethod
    def _shorten(text: str, limit: int = 220) -> str:
        cleaned = " ".join(text.split())
        if len(cleaned) <= limit:
            return cleaned
        return cleaned[: limit - 1].rstrip() + "…"
