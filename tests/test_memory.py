from __future__ import annotations

from pathlib import Path

from src.harness.memory import SurveyMemoryStore
from src.harness.schemas import CitationRecord, Claim, DraftParagraph, EvidenceCard, PlanOutput, SectionDraft, SurveyDraft


def test_survey_memory_store_persists_and_recalls(tmp_path: Path) -> None:
    memory_dir = tmp_path / "memory"
    store = SurveyMemoryStore(memory_dir, top_k=3)
    plan = PlanOutput(
        topic="World Models",
        normalized_topic="World Models",
        search_queries=["world models survey"],
        outline=["Introduction", "Conclusion"],
        writing_constraints=["Keep citations grounded."],
    )
    section = SectionDraft(
        section_id="S01",
        title="Introduction",
        summary="Introduces the topic.",
        claims=[Claim(claim_id="S01.c1", text="World models need good citation grounding.", evidence_ids=["E001"])],
        paragraphs=[DraftParagraph(paragraph_id="S01.p1", text="World models need good citation grounding.", claim_ids=["S01.c1"])],
        evidence_ids=["E001"],
    )
    evidence = EvidenceCard(
        evidence_id="E001",
        source_id="source-1",
        title="World Models Survey Anchor",
        quote="World models are often discussed through retrieval and memory.",
        summary="World models are often discussed through retrieval and memory.",
        query="world models survey",
        source_url="https://example.com/paper",
        authors=["Ada Lovelace"],
        year=2024,
        venue="Journal of Survey Harnesses",
        doi="10.1234/example.5",
        citation_key="lovelace2024",
        tags=["test"],
    )
    citation_record = CitationRecord(
        citation_id="C001",
        citation_key="lovelace2024",
        display_name="Ada Lovelace (2024). World Models Survey Anchor",
        authors=["Ada Lovelace"],
        year=2024,
        title="World Models Survey Anchor",
        venue="Journal of Survey Harnesses",
        doi="10.1234/example.5",
        url="https://example.com/paper",
        evidence_ids=["E001"],
        source_ids=["source-1"],
        canonical_key="doi:10.1234/example.5",
    )
    survey = SurveyDraft(title="World Models", markdown="# World Models", section_titles=["Introduction"], abstract="A short abstract.")

    store.remember_plan(run_id="run-1", plan=plan, context_hits=[])
    store.remember_survey(
        run_id="run-1",
        plan=plan,
        survey_draft=survey,
        section_drafts=[section],
        evidence_cards=[evidence],
        citation_records=[citation_record],
        context_hits=[],
    )

    reloaded = SurveyMemoryStore(memory_dir, top_k=3)
    results = reloaded.search("World Models", top_k=2)

    assert results
    assert reloaded.index.index_path.exists()
    assert reloaded.index.cache.cache_path.exists()
    assert "World Models" in reloaded.context_text("World Models")
