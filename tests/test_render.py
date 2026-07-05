from __future__ import annotations

from src.harness.render import render_html, render_markdown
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
    TimelineEntry,
    VerifiedSurvey,
    Verdict,
)


def _bundle():
    evidences = [
        Evidence(evidence_id="p1#0", paper_id="p1", claim_type="problem", evidence_text="Problem text.", section="Abstract"),
        Evidence(evidence_id="p1#1", paper_id="p1", claim_type="method", evidence_text="Method text about latent dynamics.", offset=12, page=3),
    ]
    discovery = Discovery(topic="World Models", papers=[PaperRef(paper_id="p1", title="Paper One", year=2023)])
    cards = Cards(topic="World Models", cards=[PaperCard(paper_id="p1", title="Paper One", year=2023, method="m", insufficient_evidence=["evaluation"])])
    taxonomy = TaxonomyResult(
        topic="World Models",
        roots=[TaxonomyNode(name="Latent Models", paper_ids=["p1"])],
        timeline=[TimelineEntry(year=2023, paper_id="p1", title="Paper One", contribution="c", evidence_ids=["p1#1"])],
    )
    draft = SurveyDraft(topic="World Models", title="World Models: Survey", subtitle="Grounded.", sections=[
        SurveySection(section_id="s0", title="Methods", claims=[
            Claim(claim_id="s0-c0", sentence="Grounded method claim.", citations=["p1#1"]),
            Claim(claim_id="s0-c1", sentence="An uncited factual claim.", citations=[]),
        ])
    ])
    verified = VerifiedSurvey(
        draft=draft,
        verdicts=[
            Verdict(claim_id="s0-c0", status="supported"),
            Verdict(claim_id="s0-c1", status="uncited", reason="no citation"),
        ],
        summary={"supported": 1, "uncited": 1},
    )
    return discovery, cards, taxonomy, verified, evidences


def test_render_html_has_citations_drawer_and_verification() -> None:
    discovery, cards, taxonomy, verified, evidences = _bundle()
    html = render_html(
        title="World Models: Survey", subtitle="Grounded.", discovery=discovery,
        cards=cards, taxonomy=taxonomy, verified=verified, evidences=evidences,
    )
    assert "World Models: Survey" in html
    assert 'class="cite" data-ev="p1#1"' in html      # clickable citation
    assert "__EVIDENCE__" in html and '"p1#1"' in html  # drawer data payload
    assert "id='drawer'" in html                        # evidence drawer
    assert "Verification" in html
    assert "Insufficient evidence for: evaluation" in html
    # the uncited claim is visibly flagged
    assert "verdict bad" in html


def test_render_html_has_a4_pdf_download_button() -> None:
    discovery, cards, taxonomy, verified, evidences = _bundle()
    html = render_html(
        title="World Models: Survey", subtitle="Grounded.", discovery=discovery,
        cards=cards, taxonomy=taxonomy, verified=verified, evidences=evidences,
    )
    # a visible download button wired to the print-to-PDF handler
    assert "id='pdf-btn'" in html
    assert "onclick='downloadPdf()'" in html
    assert "Download PDF" in html
    assert "function downloadPdf(){window.print();}" in html
    # A4 page + print stylesheet so the PDF is well-formatted, not a screen dump
    assert "@media print" in html
    assert "@page{size:A4" in html
    # collapsible sections are expanded before printing so they appear in the PDF
    assert "beforeprint" in html and "d.open=true" in html
    assert "afterprint" in html  # …and restored afterwards


def test_render_html_can_include_overview_image() -> None:
    discovery, cards, taxonomy, verified, evidences = _bundle()
    html = render_html(
        title="World Models: Survey", subtitle="Grounded.", discovery=discovery,
        cards=cards, taxonomy=taxonomy, verified=verified, evidences=evidences,
        overview_image={"path": "overview/overview.png", "caption": "Overview figure"},
    )
    assert "Overview Figure" in html
    assert '<img src="overview/overview.png"' in html
    assert "Overview figure" in html


def test_render_html_escapes_untrusted_text() -> None:
    discovery, cards, taxonomy, verified, evidences = _bundle()
    verified.draft.sections[0].claims[0].sentence = "<script>alert(1)</script>"
    html = render_html(
        title="T", subtitle="", discovery=discovery, cards=cards,
        taxonomy=taxonomy, verified=verified, evidences=evidences,
    )
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html


def test_render_html_evidence_cannot_break_out_of_script_tag() -> None:
    discovery, cards, taxonomy, verified, evidences = _bundle()
    evidences[0].evidence_text = "danger </script><script>alert(1)</script> end"
    html = render_html(
        title="T", subtitle="", discovery=discovery, cards=cards,
        taxonomy=taxonomy, verified=verified, evidences=evidences,
    )
    # the raw closing tag must not appear inside the embedded JSON payload
    payload_start = html.index("window.__EVIDENCE__=")
    payload = html[payload_start:html.index("</script>", payload_start)]
    assert "</script>" not in payload
    assert "\\u003c/script\\u003e" in payload


def test_render_markdown_has_flagged_appendix() -> None:
    _, cards, taxonomy, verified, evidences = _bundle()
    md = render_markdown(
        title="World Models: Survey", subtitle="Grounded.", cards=cards,
        taxonomy=taxonomy, verified=verified, evidences=evidences,
    )
    assert "## Appendix: flagged claims" in md
    assert "UNCITED" in md
    assert "[2]" in md  # citation number for p1#1 (2nd evidence)
    assert "## Appendix: evidence bank" in md
    assert "## Appendix: citation map" in md
    assert "- [2] `p1#1`" in md


def test_render_markdown_escapes_pipes_in_table_cells() -> None:
    _, cards, taxonomy, verified, evidences = _bundle()
    cards.cards[0].title = "A | B piped title"
    md = render_markdown(
        title="T", subtitle="", cards=cards, taxonomy=taxonomy,
        verified=verified, evidences=evidences,
    )
    assert "A \\| B piped title" in md  # pipe escaped so the table row survives
