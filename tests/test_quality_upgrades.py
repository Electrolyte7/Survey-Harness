from __future__ import annotations

import json
from pathlib import Path

from src.harness.agents.reader import ReaderAgent
from src.harness.agents.synthesizer import SynthesizerAgent
from src.harness.agents.verifier import VerifierAgent
from src.harness.agents.writer import WriterAgent
from src.harness.config import Settings
from src.harness.pipeline import HarnessPipeline
from src.harness.schemas import EvidenceChunk, EvidenceLedger, Paper, PaperCollection, PlanOutput
from src.harness.utils.json_utils import extract_json_with_markers


class FakeSciverseClient:
    def __init__(self, results):
        self.results = results
        self.calls = 0

    def semantic_search(self, arguments):
        self.calls += 1
        if isinstance(self.results, Exception):
            raise self.results
        return self.results


class FakeLLM:
    def __init__(self, response: str | list[str]):
        self.responses = response if isinstance(response, list) else [response]
        self.calls = 0

    def chat(self, prompt: str) -> str:
        self.calls += 1
        self.last_prompt = prompt
        return self.responses[min(self.calls - 1, len(self.responses) - 1)]


class BombLLM:
    def chat(self, prompt: str) -> str:
        raise AssertionError("LLM should not be called")


def _plan() -> PlanOutput:
    return PlanOutput(
        topic="Reasoning",
        normalized_topic="Reasoning",
        search_queries=["reasoning"],
        outline=["Introduction"],
    )


def _corpus() -> tuple[PaperCollection, EvidenceLedger]:
    papers = PaperCollection(
        topic="Reasoning",
        papers=[
            Paper(
                paper_id="paper_001",
                title="Reasoning Paper",
                authors=["Alice Smith"],
                year=2024,
                venue="DemoConf",
                abstract="A paper about formal reasoning.",
                source="mock",
            ),
            Paper(
                paper_id="paper_002",
                title="Reasoning Benchmarks",
                authors=["Bob Jones"],
                year=2023,
                abstract="Benchmarks for reasoning.",
                source="mock",
            ),
        ],
    )
    evidence = EvidenceLedger(
        topic="Reasoning",
        evidence=[
            EvidenceChunk(
                evidence_id="evidence_001",
                paper_id="paper_001",
                title="Reasoning Paper",
                text="Formal reasoning systems benefit from explicit symbolic constraints.",
            ),
            EvidenceChunk(
                evidence_id="evidence_002",
                paper_id="paper_002",
                title="Reasoning Benchmarks",
                text="Reasoning benchmarks evaluate generalization and robustness.",
            ),
        ],
    )
    return papers, evidence


def _settings(tmp_path: Path, api_key: str | None = None) -> Settings:
    return Settings(
        intern_api_base="https://chat.intern-ai.org.cn",
        intern_api_endpoint="/api/v1/chat/completions",
        intern_api_key=api_key,
        intern_model="intern-s2-preview",
        intern_timeout=60,
        intern_thinking_mode=True,
        intern_max_retries=3,
        output_dir=tmp_path / "outputs",
        log_dir=tmp_path / "logs",
    )


def test_sciverse_metadata_extraction_and_dedupe() -> None:
    result = {
        "ok": True,
        "hits": [
            {
                "title": "Reasoning Systems",
                "authors": [{"name": "Alice A."}, {"name": "Bob B."}],
                "published_at": "2024-05-01",
                "journal": "AI Journal",
                "DOI": "https://doi.org/10.1000/demo",
                "summary": "A rich abstract.",
                "text": "Evidence text one.",
                "external_url": "https://example.org/paper",
            },
            {
                "paper_title": "Reasoning Systems",
                "metadata": {
                    "authors": "Alice A.; Bob B.",
                    "year": "2024",
                    "venue": "Backup Venue",
                    "doi": "10.1000/demo",
                    "abstract": "Duplicate abstract.",
                },
                "chunk_text": "Evidence text one.",
            },
            {
                "doc_title": "Other Reasoning",
                "authors": [[67, 97, 114, 111, 108, 32, 67, 46], [68, 97, 110, 32, 68, 46]],
                "metadata": {
                    "publication": {"date": "2023-02-02"},
                    "container_title": "ReasonConf",
                    "links": [{"href": "https://example.org/other"}],
                    "document_doi": "10.1000/other",
                    "description": "Another abstract.",
                },
                "text": "Evidence text two.",
            },
        ],
    }
    reader = ReaderAgent(force_mock=False, sciverse_client=FakeSciverseClient(result))

    papers, evidence = reader.read(_plan())

    assert len(papers.papers) == 2
    first = papers.papers[0]
    assert first.authors == ["Alice A.", "Bob B."]
    assert first.year == 2024
    assert first.venue == "AI Journal"
    assert first.doi == "10.1000/demo"
    assert first.url == "https://example.org/paper"
    assert first.abstract == "A rich abstract."
    assert "raw" in first.metadata
    assert papers.papers[1].authors == ["Carol C.", "Dan D."]
    assert papers.papers[1].year == 2023
    assert papers.papers[1].venue == "ReasonConf"
    assert papers.papers[1].url == "https://example.org/other"
    assert papers.papers[1].doi == "10.1000/other"
    assert {item.paper_id for item in evidence.evidence} <= {paper.paper_id for paper in papers.papers}
    assert len(evidence.evidence) == 2


def test_sciverse_author_pollution_is_dropped_and_doi_url_is_generated() -> None:
    result = {
        "ok": True,
        "hits": [
            {
                "title": "Polluted Authors",
                "authors": "[[999999 1 2]]",
                "document_doi": "10.1000/generated-url",
                "text": "Evidence.",
            }
        ],
    }
    reader = ReaderAgent(force_mock=False, sciverse_client=FakeSciverseClient(result))

    papers, _ = reader.read(_plan())

    assert papers.papers[0].authors == []
    assert papers.papers[0].doi == "10.1000/generated-url"
    assert papers.papers[0].url == "https://doi.org/10.1000/generated-url"


def test_sciverse_author_duplicates_and_initials_are_deduped() -> None:
    result = {
        "ok": True,
        "hits": [
            {
                "title": "World Models for Cognitive Agents",
                "authors": [
                    "changyuan zhao",
                    "ruichen zhang",
                    "jiacheng wang",
                    "gaosheng zhao",
                    "dusit niyato",
                    "geng sun",
                    "shiwen mao",
                    "dong in kim",
                    "changyuan zhao",
                    "d. niyato",
                    "g. zhao",
                ],
                "text": "Evidence.",
            }
        ],
    }
    reader = ReaderAgent(force_mock=False, sciverse_client=FakeSciverseClient(result))

    papers, _ = reader.read(_plan())

    assert papers.papers[0].authors == [
        "changyuan zhao",
        "ruichen zhang",
        "jiacheng wang",
        "gaosheng zhao",
        "dusit niyato",
        "geng sun",
        "shiwen mao",
        "dong in kim",
    ]


def test_sciverse_inverted_author_strings_are_normalized_and_deduped() -> None:
    result = {
        "ok": True,
        "hits": [
            {
                "title": "World Models Author Formats",
                "authors": "Zhao, Changyuan; Niyato, Dusit; Changyuan Zhao; D. Niyato",
                "text": "Evidence.",
            },
            {
                "paper_title": "World Models Author Formats",
                "metadata": {"authors": "Changyuan Zhao, Dusit Niyato"},
                "chunk_text": "More evidence.",
            },
        ],
    }
    reader = ReaderAgent(force_mock=False, sciverse_client=FakeSciverseClient(result))

    papers, _ = reader.read(_plan())

    assert len(papers.papers) == 1
    assert papers.papers[0].authors == ["Changyuan Zhao", "Dusit Niyato"]


def test_extract_json_with_markers_variants() -> None:
    assert extract_json_with_markers('BEGIN_JSON\n{"topic": "T"}\nEND_JSON') == {"topic": "T"}
    assert extract_json_with_markers('Here:\n```json\n{"topic": "T"}\n```') == {"topic": "T"}
    assert extract_json_with_markers('Before {"topic": "T"} after') == {"topic": "T"}


def test_sciverse_failure_falls_back_to_mock() -> None:
    reader = ReaderAgent(force_mock=False, sciverse_client=FakeSciverseClient(RuntimeError("down")))

    papers, evidence = reader.read(_plan())

    assert papers.papers
    assert all(paper.source == "mock" for paper in papers.papers)
    assert evidence.evidence


def test_synthesizer_uses_valid_llm_json() -> None:
    papers, evidence = _corpus()
    payload = {
        "topic": "Reasoning",
        "taxonomy": [
            {
                "name": "Symbolic Reasoning",
                "description": "Logic-first methods.",
                "representative_paper_ids": ["paper_001"],
                "evidence_ids": ["evidence_001"],
            }
        ],
        "method_comparison": [],
        "open_challenges": [],
        "section_plan": ["Introduction", "Taxonomy"],
    }
    llm = FakeLLM(f"BEGIN_JSON\n{json.dumps(payload)}\nEND_JSON")

    synthesis = SynthesizerAgent(llm=llm, use_llm=True).synthesize(_plan(), papers, evidence)

    assert llm.calls == 1
    assert synthesis.taxonomy[0].name == "Symbolic Reasoning"


def test_synthesizer_repairs_unparseable_output() -> None:
    papers, evidence = _corpus()
    payload = {
        "topic": "Reasoning",
        "taxonomy": [
            {
                "name": "Repaired",
                "description": "Repaired synthesis.",
                "representative_paper_ids": ["paper_001"],
                "evidence_ids": ["evidence_001"],
            }
        ],
        "method_comparison": [],
        "open_challenges": [],
        "section_plan": [],
    }
    llm = FakeLLM(["I made a list instead of JSON.", f"BEGIN_JSON\n{json.dumps(payload)}\nEND_JSON"])

    synthesis = SynthesizerAgent(llm=llm, use_llm=True).synthesize(_plan(), papers, evidence)

    assert llm.calls == 2
    assert synthesis.taxonomy[0].name == "Repaired"


def test_synthesizer_falls_back_on_bad_json() -> None:
    papers, evidence = _corpus()

    synthesis = SynthesizerAgent(llm=FakeLLM(["not json", "still not json"]), use_llm=True).synthesize(
        _plan(), papers, evidence
    )

    assert synthesis.taxonomy
    assert synthesis.taxonomy[0].name == "Representation and State Abstraction"


def test_synthesizer_filters_unknown_ids() -> None:
    papers, evidence = _corpus()
    payload = {
        "topic": "Reasoning",
        "taxonomy": [
            {
                "name": "Mixed",
                "description": "Mixed methods.",
                "representative_paper_ids": ["paper_001", "paper_999"],
                "evidence_ids": ["evidence_001", "evidence_999"],
            }
        ],
        "method_comparison": [],
        "open_challenges": [],
        "section_plan": [],
    }

    synthesis = SynthesizerAgent(llm=FakeLLM(json.dumps(payload)), use_llm=True).synthesize(
        _plan(), papers, evidence
    )

    assert synthesis.taxonomy[0].representative_paper_ids == ["paper_001"]
    assert synthesis.taxonomy[0].evidence_ids == ["evidence_001"]


def test_synthesizer_maps_common_llm_id_aliases_and_field_names() -> None:
    papers, evidence = _corpus()
    payload = {
        "topic": "Reasoning",
        "categories": [
            {
                "category": "Alias Category",
                "summary": "Uses alternate field names and compact IDs.",
                "papers": ["P1"],
                "evidence": ["E1"],
            }
        ],
        "methods": [
            {
                "name": "Alias Method",
                "idea": "A method with recoverable IDs.",
                "pros": ["Recoverable"],
                "weaknesses": ["Needs validation"],
                "papers": ["paper_2"],
                "evidence": ["evidence_2"],
            }
        ],
        "challenges": [
            {
                "name": "Alias Challenge",
                "summary": "Evidence aliases should map back to stored IDs.",
                "evidence": ["[E2]"],
            }
        ],
        "sections": ["Introduction", "Taxonomy"],
    }

    synthesis = SynthesizerAgent(llm=FakeLLM(f"BEGIN_JSON\n{json.dumps(payload)}\nEND_JSON"), use_llm=True).synthesize(
        _plan(), papers, evidence
    )

    assert synthesis.taxonomy[0].representative_paper_ids == ["paper_001"]
    assert synthesis.taxonomy[0].evidence_ids == ["evidence_001"]
    assert synthesis.method_comparison[0].representative_paper_ids == ["paper_002"]
    assert synthesis.method_comparison[0].evidence_ids == ["evidence_002"]
    assert synthesis.open_challenges[0].evidence_ids == ["evidence_002"]


def test_synthesizer_mock_mode_does_not_call_llm() -> None:
    papers, evidence = _corpus()

    synthesis = SynthesizerAgent(llm=BombLLM(), use_llm=False).synthesize(_plan(), papers, evidence)

    assert synthesis.taxonomy


def test_writer_uses_valid_llm_markdown() -> None:
    papers, evidence = _corpus()
    synthesis = SynthesizerAgent().synthesize(_plan(), papers, evidence)
    markdown = """# Reasoning: A Survey

## Abstract
Reasoning systems use symbolic constraints [P1]. <!-- evidence: evidence_001 -->

## References
- placeholder
"""
    writer = WriterAgent(llm=FakeLLM(markdown), use_llm=True)

    draft = writer.write("Reasoning", papers, evidence, synthesis)

    assert "Reasoning systems use symbolic constraints" in draft.markdown
    assert "Unknown" not in draft.markdown
    assert "evidence_001" in draft.used_evidence_ids
    assert draft.used_paper_ids == ["paper_001", "paper_002"]


def test_writer_falls_back_without_references() -> None:
    papers, evidence = _corpus()
    synthesis = SynthesizerAgent().synthesize(_plan(), papers, evidence)
    markdown = """# LLM Draft

## Abstract
Reasoning systems use symbolic constraints [P1]. <!-- evidence: evidence_001 -->

## Introduction
This body came from the LLM and should be preserved even without a references section.
"""

    draft = WriterAgent(llm=FakeLLM(markdown), use_llm=True).write("Reasoning", papers, evidence, synthesis)

    assert "This body came from the LLM" in draft.markdown
    assert "## References" in draft.markdown


def test_writer_replaces_llm_references() -> None:
    papers, evidence = _corpus()
    synthesis = SynthesizerAgent().synthesize(_plan(), papers, evidence)
    markdown = """# LLM Draft

## Abstract
Reasoning systems use symbolic constraints [P1]. <!-- evidence: evidence_001 -->

## References
- [P999] Invented. Bad Ref. 1900.
"""

    draft = WriterAgent(llm=FakeLLM(markdown), use_llm=True).write("Reasoning", papers, evidence, synthesis)

    assert "Invented" not in draft.markdown
    assert "Reasoning Paper" in draft.markdown


def test_writer_replaces_single_hash_references() -> None:
    papers, evidence = _corpus()
    synthesis = SynthesizerAgent().synthesize(_plan(), papers, evidence)
    markdown = """# Title
Reasoning Draft

# Abstract
Reasoning systems use symbolic constraints [P1]. <!-- evidence: evidence_001 -->

# References
[P999] Invented. Bad Ref. 1900.
"""

    draft = WriterAgent(llm=FakeLLM(markdown), use_llm=True).write("Reasoning", papers, evidence, synthesis)

    assert "# Reasoning Draft" in draft.markdown
    assert "## Abstract" in draft.markdown
    assert "Invented" not in draft.markdown
    assert "## References" in draft.markdown


def test_writer_invalid_body_label_falls_back() -> None:
    papers, evidence = _corpus()
    synthesis = SynthesizerAgent().synthesize(_plan(), papers, evidence)
    markdown = """# Bad Draft

## Abstract
This cites an invalid body label [P999]. <!-- evidence: evidence_001 -->
"""

    draft = WriterAgent(llm=FakeLLM(markdown), use_llm=True).write("Reasoning", papers, evidence, synthesis)

    assert "# Reasoning: A Survey" in draft.markdown
    assert "[P999]" not in draft.markdown


def test_writer_thinking_process_without_survey_sections_falls_back() -> None:
    papers, evidence = _corpus()
    synthesis = SynthesizerAgent().synthesize(_plan(), papers, evidence)
    markdown = """Thinking Process:

1. **Analyze the Request:** write the survey.
2. **Plan the Structure:** use Abstract and Introduction later.
3. **Constraint Check:** use only provided references.
"""

    draft = WriterAgent(llm=FakeLLM(markdown), use_llm=True).write("Reasoning", papers, evidence, synthesis)

    assert "Thinking Process" not in draft.markdown
    assert "# Reasoning: A Survey" in draft.markdown
    assert "## Abstract" in draft.markdown


def test_writer_without_evidence_markers_falls_back() -> None:
    papers, evidence = _corpus()
    synthesis = SynthesizerAgent().synthesize(_plan(), papers, evidence)
    markdown = """# LLM Draft

## Abstract
Reasoning systems use symbolic constraints [P1].
"""

    draft = WriterAgent(llm=FakeLLM(markdown), use_llm=True).write("Reasoning", papers, evidence, synthesis)

    assert "# Reasoning: A Survey" in draft.markdown
    assert "<!-- evidence:" in draft.markdown


def test_writer_sanitizes_unknown_evidence_id() -> None:
    papers, evidence = _corpus()
    synthesis = SynthesizerAgent().synthesize(_plan(), papers, evidence)
    markdown = """# Reasoning: A Survey

## Abstract
Reasoning systems use symbolic constraints [P1]. <!-- evidence: evidence_001, evidence_999 -->

## References
- placeholder
"""

    draft = WriterAgent(llm=FakeLLM(markdown), use_llm=True).write("Reasoning", papers, evidence, synthesis)

    assert "evidence_001" in draft.markdown
    assert "evidence_999" not in draft.markdown


def test_writer_mock_mode_does_not_call_llm() -> None:
    papers, evidence = _corpus()
    synthesis = SynthesizerAgent().synthesize(_plan(), papers, evidence)

    draft = WriterAgent(llm=BombLLM(), use_llm=False).write("Reasoning", papers, evidence, synthesis)

    assert "# Reasoning: A Survey" in draft.markdown


def test_verifier_llm_supported_claim_checks() -> None:
    papers, evidence = _corpus()
    markdown = """# Reasoning

## Abstract
Reasoning systems use symbolic constraints. <!-- evidence: evidence_001 -->

## References
- [P1] Alice Smith. Reasoning Paper. 2024; source: mock.
"""
    payload = {
        "claim_checks": [
            {
                "claim_id": "claim_001",
                "claim": "Reasoning systems use symbolic constraints.",
                "status": "supported",
                "evidence_ids": ["evidence_001"],
                "reason": "Directly stated.",
            }
        ]
    }

    report, _ = VerifierAgent(llm=FakeLLM(json.dumps(payload)), use_llm=True).verify(
        "Reasoning", markdown, papers, evidence
    )

    assert report.claim_checks
    assert report.claim_checks[0].claim_id == "claim_001"
    assert report.claim_checks[0].status == "supported"


def test_verifier_llm_unsupported_sets_failed() -> None:
    papers, evidence = _corpus()
    markdown = """# Reasoning

## Abstract
Reasoning systems solve every benchmark. <!-- evidence: evidence_001 -->

## References
- [P1] Alice Smith. Reasoning Paper. 2024; source: mock.
"""
    payload = {
        "claim_checks": [
            {
                "claim_id": "claim_001",
                "claim": "Reasoning systems solve every benchmark.",
                "status": "unsupported",
                "evidence_ids": ["evidence_001"],
                "reason": "Evidence does not make this claim.",
            }
        ]
    }

    report, _ = VerifierAgent(llm=FakeLLM(json.dumps(payload)), use_llm=True).verify(
        "Reasoning", markdown, papers, evidence
    )

    assert report.passed is False
    assert any(issue.issue_type == "unsupported_claim" for issue in report.issues)


def test_verifier_batch_bad_json_per_claim_success() -> None:
    papers, evidence = _corpus()
    markdown = """# Reasoning

## Abstract
Reasoning systems use symbolic constraints. <!-- evidence: evidence_001 -->

## References
- [P1] Alice Smith. Reasoning Paper. 2024; source: mock.
"""
    payload = {
        "claim_id": "claim_001",
        "status": "supported",
        "evidence_ids": ["evidence_001"],
        "reason": "Single-claim verification succeeded.",
        "suggestion": None,
    }
    llm = FakeLLM(["bad batch", f"BEGIN_JSON\n{json.dumps(payload)}\nEND_JSON"])

    report, _ = VerifierAgent(llm=llm, use_llm=True).verify("Reasoning", markdown, papers, evidence)

    assert llm.calls == 2
    assert report.claim_checks[0].reason == "Single-claim verification succeeded."


def test_verifier_batch_claim_ids_can_be_out_of_order() -> None:
    papers, evidence = _corpus()
    markdown = """# Reasoning

## Abstract
Reasoning systems use symbolic constraints. <!-- evidence: evidence_001 -->

## Introduction
Reasoning benchmarks evaluate robustness. <!-- evidence: evidence_002 -->

## References
- [P1] Alice Smith. Reasoning Paper. 2024; source: mock.
- [P2] Bob Jones. Reasoning Benchmarks. 2023; source: mock.
"""
    payload = {
        "claim_checks": [
            {
                "claim_id": "claim_002",
                "status": "supported",
                "evidence_ids": ["evidence_002"],
                "reason": "Second claim.",
            },
            {
                "claim_id": "claim_001",
                "status": "supported",
                "evidence_ids": ["evidence_001"],
                "reason": "First claim.",
            },
        ]
    }

    report, _ = VerifierAgent(llm=FakeLLM(json.dumps(payload)), use_llm=True).verify(
        "Reasoning", markdown, papers, evidence
    )

    assert [check.reason for check in report.claim_checks[:2]] == ["First claim.", "Second claim."]


def test_verifier_bad_llm_output_falls_back() -> None:
    papers, evidence = _corpus()
    markdown = """# Reasoning

## Abstract
Reasoning systems use symbolic constraints. <!-- evidence: evidence_001 -->

## References
- [P1] Alice Smith. Reasoning Paper. 2024; source: mock.
"""

    report, _ = VerifierAgent(llm=FakeLLM("bad"), use_llm=True).verify("Reasoning", markdown, papers, evidence)

    assert report.claim_checks
    assert report.claim_checks[0].status == "supported"


def test_verifier_marks_unmarked_paragraph_as_weak() -> None:
    papers, evidence = _corpus()
    markdown = """# Reasoning

## Abstract
Reasoning systems use symbolic constraints without an evidence marker.

## References
- [P1] Alice Smith. Reasoning Paper. 2024; source: mock.
"""

    report, _ = VerifierAgent(use_llm=False).verify("Reasoning", markdown, papers, evidence)

    assert any(check.status == "weakly_supported" for check in report.claim_checks)
    assert report.passed is False


def test_pipeline_mock_does_not_call_stage_llm(tmp_path: Path) -> None:
    pipeline = HarnessPipeline(force_mock=True, settings=_settings(tmp_path))

    assert pipeline.synthesizer.use_llm is False
    assert pipeline.writer.use_llm is False
    assert pipeline.verifier.use_llm is False
