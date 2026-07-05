from __future__ import annotations

from src.harness.web.render import build_paper_lookup, render_survey_html


def _papers_payload() -> dict[str, object]:
    return {
        "topic": "World Models",
        "papers": [
            {
                "paper_id": "paper_001",
                "title": "Paper <Title> & Safety",
                "authors": ["Alice <A>", "Bob & Co"],
                "year": 2024,
                "venue": "Demo <Conf>",
                "source": "mock & live",
                "url": "https://example.com/paper?q=<x>&ref=1",
                "doi": "10.1000/<demo>",
            }
        ],
    }


def test_build_paper_lookup_maps_p1_to_first_paper() -> None:
    lookup = build_paper_lookup(_papers_payload())

    assert lookup["P1"]["title"] == "Paper <Title> & Safety"
    assert lookup["P1"]["authors"] == ["Alice <A>", "Bob & Co"]
    assert lookup["P1"]["year"] == 2024


def test_valid_citation_renders_span_with_escaped_metadata() -> None:
    rendered = render_survey_html("## Introduction\nClaim supported by [P1].", _papers_payload())

    assert 'class="citation"' in rendered
    assert "Paper &lt;Title&gt; &amp; Safety" in rendered
    assert "Alice &lt;A&gt;, Bob &amp; Co" in rendered
    assert "Demo &lt;Conf&gt;" in rendered
    assert "https://example.com/paper?q=&lt;x&gt;&amp;ref=1" in rendered
    assert "10.1000/&lt;demo&gt;" in rendered


def test_reference_section_citations_do_not_render_tooltips() -> None:
    rendered = render_survey_html(
        "## Introduction\nClaim supported by [P1].\n\n"
        "## References\n- [P1] Alice A. Paper Title. 2024.",
        _papers_payload(),
    )

    intro_html, references_html = rendered.split("<summary>References</summary>")
    assert 'class="citation"' in intro_html
    assert 'class="citation"' not in references_html
    assert "citation-tooltip" not in references_html


def test_tooltip_authors_are_deduped() -> None:
    payload = _papers_payload()
    payload["papers"][0]["authors"] = [
        "changyuan zhao",
        "changyuan zhao",
        "dusit niyato",
        "d. niyato",
    ]

    rendered = render_survey_html("## Introduction\nClaim [P1].", payload)

    assert rendered.count("changyuan zhao") == 1
    assert rendered.count("dusit niyato") == 1
    assert "d. niyato" not in rendered


def test_missing_citation_does_not_create_fake_tooltip() -> None:
    rendered = render_survey_html("## Introduction\nUnknown citation [P999].", _papers_payload())

    assert "[P999]" in rendered
    assert 'class="citation"' not in rendered
    assert "citation-tooltip" not in rendered


def test_evidence_marker_is_not_rendered_as_raw_comment() -> None:
    rendered = render_survey_html(
        "## Introduction\nTraceable claim. <!-- evidence: evidence_001, <bad> -->",
        _papers_payload(),
    )

    assert "<!-- evidence:" not in rendered
    assert "evidence-badge" in rendered
    assert "evidence_001" in rendered
    assert "&lt;bad&gt;" in rendered


def test_basic_markdown_renders_to_html() -> None:
    rendered = render_survey_html("# Title\n\n## Abstract\nThis is **bold**.", _papers_payload())

    assert "<h1" in rendered
    assert "<strong>bold</strong>" in rendered
    assert "<p>This is" in rendered


def test_markdown_image_renders_to_img() -> None:
    rendered = render_survey_html(
        "## Representative Methods\n![Figure 1: demo](figures/demo.png)",
        _papers_payload(),
    )

    assert "<img" in rendered
    assert 'src="figures/demo.png"' in rendered


def test_asset_base_url_rewrites_safe_image_src() -> None:
    rendered = render_survey_html(
        "## Representative Methods\n![Figure 1: demo](figures/demo.png)",
        _papers_payload(),
        asset_base_url="/api/jobs/job-1/assets/",
    )

    assert 'src="/api/jobs/job-1/assets/figures/demo.png"' in rendered


def test_asset_base_url_rewrites_overview_image_src() -> None:
    rendered = render_survey_html(
        "# World Models\n\n![Survey overview visual abstract](overview/overview.png)",
        _papers_payload(),
        asset_base_url="/api/jobs/job-1/assets/",
    )

    assert 'src="/api/jobs/job-1/assets/overview/overview.png"' in rendered


def test_dangerous_image_paths_are_removed() -> None:
    rendered = render_survey_html(
        "## Representative Methods\n"
        "![bad](../secret.png)\n\n"
        "![bad2](https://evil.example/x.png)\n\n"
        "![bad3](javascript:alert(1))\n\n"
        "![bad4](figures/..%2fsecret.png)\n\n"
        "![bad5](data:image/png;base64,AAAA)\n\n"
        "![good](figures/good.png)",
        _papers_payload(),
        asset_base_url="/api/jobs/job-1/assets/",
    )

    assert "../secret" not in rendered
    assert "evil.example" not in rendered
    assert "javascript:" not in rendered
    assert "..%2fsecret" not in rendered
    assert "data:image" not in rendered
    assert 'src="/api/jobs/job-1/assets/figures/good.png"' in rendered


def test_h2_sections_are_wrapped_in_details() -> None:
    rendered = render_survey_html(
        "## Introduction\nOpen section.\n\n## Background\nCollapsed section.",
        _papers_payload(),
    )

    assert '<details class="survey-section" open>' in rendered
    assert "<summary>Introduction</summary>" in rendered
    assert rendered.count('<details class="survey-section" open>') == 2
    assert "<summary>Background</summary>" in rendered


def test_dangerous_html_tags_are_stripped() -> None:
    rendered = render_survey_html(
        "## Introduction\nSafe text.<script>alert(1)</script>"
        "<style>body{display:none}</style><iframe src='x'></iframe>"
        "<object data='x'></object><embed src='x'>",
        _papers_payload(),
    )
    lowered = rendered.lower()

    assert "<script" not in lowered
    assert "alert(1)" not in rendered
    assert "<style" not in lowered
    assert "<iframe" not in lowered
    assert "<object" not in lowered
    assert "<embed" not in lowered
