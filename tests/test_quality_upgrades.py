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
    def __init__(self, response: str):
        self.response = response
        self.calls = 0

    def chat(self, prompt: str) -> str:
        self.calls += 1
        self.last_prompt = prompt
        return self.response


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
                "date": "2023-02-02",
                "conference": "ReasonConf",
                "description": "Another abstract.",
                "landing_page": "https://example.org/other",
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
    assert {item.paper_id for item in evidence.evidence} <= {paper.paper_id for paper in papers.papers}
    assert len(evidence.evidence) == 2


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
    llm = FakeLLM(json.dumps(payload))

    synthesis = SynthesizerAgent(llm=llm, use_llm=True).synthesize(_plan(), papers, evidence)

    assert llm.calls == 1
    assert synthesis.taxonomy[0].name == "Symbolic Reasoning"


def test_synthesizer_falls_back_on_bad_json() -> None:
    papers, evidence = _corpus()

    synthesis = SynthesizerAgent(llm=FakeLLM("not json"), use_llm=True).synthesize(_plan(), papers, evidence)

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

    draft = WriterAgent(llm=FakeLLM("# Draft\nNo references."), use_llm=True).write(
        "Reasoning", papers, evidence, synthesis
    )

    assert "# Reasoning: A Survey" in draft.markdown
    assert "## References" in draft.markdown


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
