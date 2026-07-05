from __future__ import annotations

from src.harness.schemas import (
    Cards,
    Claim,
    Discovery,
    Evidence,
    PaperCard,
    PaperRef,
    SurveyDraft,
    SurveySection,
    TaxonomyNode,
    TaxonomyResult,
    VerifiedSurvey,
    Verdict,
)


def test_paper_ref_defaults() -> None:
    ref = PaperRef(paper_id="ha2018-world-models")
    assert ref.authors == [] and ref.year is None and ref.source == "sciverse"


def test_partial_card_validates_with_defaults() -> None:
    card = PaperCard.model_validate({"paper_id": "p1", "method": "latent dynamics"})
    assert card.method == "latent dynamics"
    assert card.evidence_ids == [] and card.insufficient_evidence == []


def test_recursive_taxonomy_node() -> None:
    root = TaxonomyNode(name="World Models", children=[TaxonomyNode(name="RL")])
    assert root.children[0].name == "RL"


def test_verified_survey_roundtrips_nested_draft() -> None:
    draft = SurveyDraft(
        topic="t",
        sections=[SurveySection(section_id="s0", claims=[Claim(claim_id="c0", sentence="x")])],
    )
    vs = VerifiedSurvey(draft=draft, verdicts=[Verdict(claim_id="c0", status="supported")], summary={"supported": 1})
    dumped = vs.model_dump()
    again = VerifiedSurvey.model_validate(dumped)
    assert again.draft.sections[0].claims[0].claim_id == "c0"
    assert again.summary == {"supported": 1}


def test_evidence_and_discovery_containers() -> None:
    disc = Discovery(topic="t", papers=[PaperRef(paper_id="p1")])
    ev = Evidence(evidence_id="p1#0", paper_id="p1", evidence_text="text")
    cards = Cards(topic="t", cards=[PaperCard(paper_id="p1")])
    tax = TaxonomyResult(topic="t")
    assert disc.papers[0].paper_id == "p1"
    assert ev.evidence_id == "p1#0" and ev.claim_type == "method"
    assert cards.cards[0].paper_id == "p1"
    assert tax.roots == [] and tax.timeline == []
