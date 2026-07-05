from __future__ import annotations

import json

from src.harness.agents.card_agent import CardAgent
from src.harness.agents.relevance_agent import RelevanceAgent
from src.harness.agents.taxonomy_agent import TaxonomyAgent
from src.harness.agents.verifier_agent import VerifierAgent, _normalize_status
from src.harness.agents.writer_agent import WriterAgent
from src.harness.llm.mock import MockLLM
from src.harness.schemas import (
    Cards,
    Claim,
    Evidence,
    PaperCard,
    PaperRef,
    SurveyDraft,
    SurveySection,
)


class ScriptedLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply

    def chat(self, prompt: str) -> str:
        return self.reply


class BrokenLLM:
    def chat(self, prompt: str) -> str:
        raise RuntimeError("llm down")


def _evidence(paper_id="p1"):
    return [
        Evidence(evidence_id=f"{paper_id}#0", paper_id=paper_id, claim_type="problem", evidence_text="It targets latent dynamics modeling."),
        Evidence(evidence_id=f"{paper_id}#1", paper_id=paper_id, claim_type="method", evidence_text="It learns a world model and plans in latent space."),
        Evidence(evidence_id=f"{paper_id}#2", paper_id=paper_id, claim_type="result", evidence_text="It reports strong results on control tasks."),
    ]


# --- CardAgent -------------------------------------------------------------


def test_card_agent_grounded_with_mock_llm() -> None:
    paper = PaperRef(paper_id="p1", title="Paper One", year=2023)
    card = CardAgent(MockLLM()).build_card(paper, _evidence())
    assert card.paper_id == "p1"
    assert card.method  # filled from method evidence
    assert set(card.evidence_ids) <= {"p1#0", "p1#1", "p1#2"}


def test_card_agent_drops_hallucinated_citations() -> None:
    reply = json.dumps({"card": {"paper_id": "p1", "method": "x", "evidence_ids": ["p1#1", "GHOST#9"]}})
    card = CardAgent(ScriptedLLM(reply)).build_card(PaperRef(paper_id="p1"), _evidence())
    assert card.evidence_ids == ["p1#1"]  # GHOST#9 is not in the bank


def test_card_agent_fallback_is_still_grounded() -> None:
    card = CardAgent(BrokenLLM()).build_card(PaperRef(paper_id="p1", title="P"), _evidence())
    assert card.method == "It learns a world model and plans in latent space."
    assert card.evidence_ids == ["p1#0", "p1#1", "p1#2"]
    assert "training_objective" in card.insufficient_evidence


# --- TaxonomyAgent ---------------------------------------------------------


def test_taxonomy_agent_fallback_builds_timeline() -> None:
    cards = Cards(topic="World Models", cards=[
        PaperCard(paper_id="a", title="A", year=2020, core_idea="idea a"),
        PaperCard(paper_id="b", title="B", year=2018, core_idea="idea b"),
    ])
    tax = TaxonomyAgent(BrokenLLM()).build(cards)
    assert len(tax.roots) == 1 and set(tax.roots[0].paper_ids) == {"a", "b"}
    assert [t.year for t in tax.timeline] == [2018, 2020]  # sorted by year


def test_taxonomy_agent_with_mock_llm_distributes_papers() -> None:
    cards = Cards(topic="World Models", cards=[
        PaperCard(paper_id="bruce2024-genie", title="Genie: Generative Interactive Environments", year=2024, core_idea="video worlds"),
    ])
    tax = TaxonomyAgent(MockLLM()).build(cards)
    assert any("bruce2024-genie" in r.paper_ids for r in tax.roots)


# --- WriterAgent -----------------------------------------------------------


def test_writer_agent_keeps_only_valid_citations() -> None:
    reply = json.dumps({"section": {"claims": [
        {"sentence": "Grounded sentence.", "claim_type": "method", "citations": ["p1#1", "BAD#0"]},
        {"sentence": "A transition.", "is_speculation": True, "citations": []},
    ]}})
    section = WriterAgent(ScriptedLLM(reply)).write_section("s0", "Methods", _evidence())
    assert section.claims[0].citations == ["p1#1"]
    assert section.claims[0].claim_id == "s0-c0"
    assert section.claims[1].is_speculation is True


def test_writer_agent_fallback_cites_each_evidence() -> None:
    section = WriterAgent(BrokenLLM()).write_section("s0", "Methods", _evidence())
    assert len(section.claims) == 3
    assert all(c.citations for c in section.claims)  # every fallback claim is cited


# --- VerifierAgent ---------------------------------------------------------


def _draft(claim: Claim) -> SurveyDraft:
    return SurveyDraft(topic="t", sections=[SurveySection(section_id="s0", claims=[claim])])


def _verdict(claim: Claim, evidences, llm=None):
    vs = VerifierAgent(llm or MockLLM()).verify(_draft(claim), evidences)
    return vs.verdicts[0]


def test_verifier_flags_uncited_factual_claim() -> None:
    v = _verdict(Claim(claim_id="c0", sentence="A factual assertion.", citations=[]), _evidence())
    assert v.status == "uncited"


def test_verifier_allows_uncited_speculation() -> None:
    v = _verdict(Claim(claim_id="c0", sentence="This section reviews methods.", is_speculation=True), _evidence())
    assert v.status == "not_applicable"


def test_verifier_flags_dangling_citation() -> None:
    v = _verdict(Claim(claim_id="c0", sentence="X.", citations=["missing#0"]), _evidence())
    assert v.status == "unsupported"


def test_verifier_supports_grounded_claim() -> None:
    claim = Claim(claim_id="c0", sentence="It learns a world model and plans in latent space.", citations=["p1#1"])
    assert _verdict(claim, _evidence()).status == "supported"


def test_verifier_numeric_guard_downgrades_to_overclaim() -> None:
    # LLM says supported, but the number 500 is not in the cited evidence.
    ev = [Evidence(evidence_id="p1#1", paper_id="p1", evidence_text="It solves many control tasks.")]
    claim = Claim(claim_id="c0", sentence="It solves 500 tasks.", citations=["p1#1"])
    v = _verdict(claim, ev, llm=ScriptedLLM(json.dumps({"status": "supported", "reason": "ok"})))
    assert v.status == "overclaim" and v.strict is True


def test_verifier_lexical_fallback_when_llm_broken() -> None:
    claim = Claim(claim_id="c0", sentence="It learns a world model and plans in latent space.", citations=["p1#1"])
    v = _verdict(claim, _evidence(), llm=BrokenLLM())
    assert v.status == "supported" and "lexical" in v.reason


# --- regression tests for reviewed bugs ------------------------------------


def test_normalize_status_does_not_invert_unsupported() -> None:
    # The core anti-hallucination bug: "unsupported" variants must NOT map to supported.
    assert _normalize_status("not supported") == "unsupported"
    assert _normalize_status("unsupported.") == "unsupported"
    assert _normalize_status("UNSUPPORTED (weak match)") == "unsupported"
    assert _normalize_status("uncited") == "uncited"
    assert _normalize_status("partially supported") == "partially_supported"
    assert _normalize_status("this is an overclaim") == "overclaim"
    assert _normalize_status("supported") == "supported"
    assert _normalize_status("fully supported by the evidence") == "supported"


def test_numeric_guard_uses_exact_token_not_substring() -> None:
    # '5' must not be treated as supported by evidence that only says '50'.
    ev = [Evidence(evidence_id="p1#1", paper_id="p1", evidence_text="The model uses 50 layers.")]
    claim = Claim(claim_id="c0", sentence="The model uses 5 layers.", citations=["p1#1"])
    v = _verdict(claim, ev, llm=ScriptedLLM(json.dumps({"status": "supported"})))
    assert v.status == "overclaim"


def test_numeric_guard_tolerates_trailing_punctuation() -> None:
    ev = [Evidence(evidence_id="p1#1", paper_id="p1", evidence_text="Dreamer, introduced in 2018, learns.")]
    claim = Claim(claim_id="c0", sentence="Dreamer was introduced in 2018.", citations=["p1#1"])
    v = _verdict(claim, ev, llm=ScriptedLLM(json.dumps({"status": "supported"})))
    assert v.status == "supported"  # '2018.' normalizes to match '2018,'


def test_speculation_with_figure_is_not_exempt() -> None:
    claim = Claim(
        claim_id="c0",
        sentence="Our approach is the first to reach 99% accuracy.",
        citations=[],
        is_speculation=True,
    )
    v = _verdict(claim, _evidence())
    assert v.status == "uncited"  # a figure/superlative can't hide behind is_speculation


def test_superlative_absent_from_evidence_is_overclaim() -> None:
    ev = [Evidence(evidence_id="p1#1", paper_id="p1", evidence_text="Dreamer imagines future trajectories.")]
    claim = Claim(claim_id="c0", sentence="Dreamer is the first agent to imagine futures.", citations=["p1#1"])
    v = _verdict(claim, ev, llm=ScriptedLLM(json.dumps({"status": "supported"})))
    assert v.status == "overclaim"  # 'first' is not in the evidence


def test_relevance_agent_keeps_only_llm_selected_papers() -> None:
    papers = [PaperRef(paper_id="p1", title="World Models"), PaperRef(paper_id="p2", title="Ha Ha Ha Laughter"), PaperRef(paper_id="p3", title="Dreamer RL")]
    llm = ScriptedLLM(json.dumps({"relevant_ids": ["p1", "p3"]}))
    kept = RelevanceAgent(llm).filter("World Models", papers, max_keep=10)
    assert [p.paper_id for p in kept] == ["p1", "p3"]


def test_relevance_agent_keeps_all_on_failure() -> None:
    papers = [PaperRef(paper_id="p1"), PaperRef(paper_id="p2")]
    kept = RelevanceAgent(BrokenLLM()).filter("World Models", papers, max_keep=10)
    assert [p.paper_id for p in kept] == ["p1", "p2"]  # never nuke the survey


def test_relevance_agent_keeps_all_when_no_known_ids_returned() -> None:
    papers = [PaperRef(paper_id="p1"), PaperRef(paper_id="p2")]
    llm = ScriptedLLM(json.dumps({"relevant_ids": ["ghost"]}))  # none match
    kept = RelevanceAgent(llm).filter("World Models", papers, max_keep=10)
    assert len(kept) == 2  # fall back to keep-all rather than drop everything


def test_verifier_concurrent_matches_sequential_order_and_verdicts() -> None:
    claims = [
        Claim(
            claim_id=f"c{i}",
            section_id="s0",
            sentence="It learns a world model and plans in latent space.",
            citations=["p1#1"],
        )
        for i in range(8)
    ]
    draft = SurveyDraft(topic="t", sections=[SurveySection(section_id="s0", claims=claims)])

    seq = VerifierAgent(MockLLM(), max_workers=1).verify(draft, _evidence())
    par = VerifierAgent(MockLLM(), max_workers=4).verify(draft, _evidence())

    assert [v.claim_id for v in par.verdicts] == [v.claim_id for v in seq.verdicts]
    assert [v.status for v in par.verdicts] == [v.status for v in seq.verdicts]
    assert par.summary == seq.summary
