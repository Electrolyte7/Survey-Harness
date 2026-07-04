from __future__ import annotations

import html as html_lib
import re
from typing import Any
from urllib.parse import quote

import markdown as markdown_lib

from src.harness.utils.authors import dedupe_authors
from src.harness.web.assets import normalize_figure_asset_path

EVIDENCE_COMMENT_RE = re.compile(r"<!--\s*evidence:\s*(.*?)\s*-->", re.IGNORECASE | re.DOTALL)
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
DANGEROUS_BLOCK_RE = re.compile(
    r"<\s*(script|style|iframe|object|embed)\b[^>]*>.*?<\s*/\s*\1\s*>",
    re.IGNORECASE | re.DOTALL,
)
DANGEROUS_TAG_RE = re.compile(
    r"<\s*/?\s*(script|style|iframe|object|embed)\b[^>]*>",
    re.IGNORECASE,
)
RAW_HTML_TAG_RE = re.compile(r"</?[A-Za-z][^>\n]*>")
CITATION_RE = re.compile(r"\[P([1-9]\d*)\]")
H2_RE = re.compile(r"<h2(?P<attrs>[^>]*)>(?P<title>.*?)</h2>", re.DOTALL)
BLOCKQUOTE_RE = re.compile(r"<blockquote>\s*(?P<body>.*?)</blockquote>", re.DOTALL)
TAG_RE = re.compile(r"<[^>]+>")
DEFAULT_OPEN_SECTIONS = {"abstract", "introduction"}
IMG_TAG_RE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
SRC_ATTR_RE = re.compile(
    r"\bsrc\s*=\s*(?P<quote>['\"])(?P<quoted>.*?)(?P=quote)|\bsrc\s*=\s*(?P<bare>[^\s>]+)",
    re.IGNORECASE | re.DOTALL,
)


def build_paper_lookup(papers_payload: Any) -> dict[str, dict[str, Any]]:
    payload = _model_dump(papers_payload)
    if isinstance(payload, dict):
        papers = payload.get("papers", [])
    elif isinstance(payload, list):
        papers = payload
    else:
        papers = []

    lookup: dict[str, dict[str, Any]] = {}
    for index, paper in enumerate(papers, start=1):
        paper_data = _model_dump(paper)
        if not isinstance(paper_data, dict):
            continue
        lookup[f"P{index}"] = {
            "title": paper_data.get("title") or "Untitled paper",
            "authors": paper_data.get("authors") or [],
            "year": paper_data.get("year"),
            "venue": paper_data.get("venue") or "",
            "source": paper_data.get("source") or "",
            "url": paper_data.get("url") or "",
            "doi": paper_data.get("doi") or "",
        }
    return lookup


def render_survey_html(
    markdown_text: str,
    papers_payload: Any,
    *,
    open_all_sections: bool = True,
    asset_base_url: str | None = None,
) -> str:
    prepared_markdown, evidence_html = _prepare_markdown(markdown_text)
    rendered = markdown_lib.markdown(
        prepared_markdown,
        extensions=["extra", "tables", "fenced_code", "toc"],
        output_format="html5",
    )
    rendered = _sanitize_image_sources(rendered, asset_base_url=asset_base_url)
    rendered = _restore_evidence_badges(rendered, evidence_html)
    rendered = _link_citations(rendered, build_paper_lookup(papers_payload))
    rendered = _mark_verification_blockquotes(rendered)
    rendered = _wrap_h2_sections(rendered, open_all_sections=open_all_sections)
    return rendered


def render_html_document(fragment_html: str, topic: str) -> str:
    safe_topic = html_lib.escape(topic, quote=True)
    return (
        "<!doctype html>"
        '<html lang="en">'
        "<head>"
        '<meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{safe_topic} - Survey Harness</title>"
        "</head>"
        "<body>"
        '<main class="print-document">'
        '<article class="survey-result">'
        f"{fragment_html}"
        "</article>"
        "</main>"
        "</body>"
        "</html>"
    )


def _prepare_markdown(markdown_text: str) -> tuple[str, list[str]]:
    text = DANGEROUS_BLOCK_RE.sub("", markdown_text)
    evidence_html: list[str] = []

    def evidence_replacement(match: re.Match[str]) -> str:
        ids = _parse_evidence_ids(match.group(1))
        token = f"@@SURVEY_EVIDENCE_{len(evidence_html)}@@"
        evidence_html.append(_evidence_badges(ids))
        return f" {token} "

    text = EVIDENCE_COMMENT_RE.sub(evidence_replacement, text)
    text = HTML_COMMENT_RE.sub("", text)
    text = DANGEROUS_TAG_RE.sub("", text)
    text = RAW_HTML_TAG_RE.sub(lambda match: html_lib.escape(match.group(0)), text)
    return text, evidence_html


def _restore_evidence_badges(rendered: str, evidence_html: list[str]) -> str:
    for index, badge_html in enumerate(evidence_html):
        rendered = rendered.replace(f"@@SURVEY_EVIDENCE_{index}@@", badge_html)
    return rendered


def _sanitize_image_sources(rendered: str, *, asset_base_url: str | None) -> str:
    def replacement(match: re.Match[str]) -> str:
        tag = match.group(0)
        src_match = SRC_ATTR_RE.search(tag)
        if src_match is None:
            return ""
        raw_src = src_match.group("quoted") if src_match.group("quoted") is not None else src_match.group("bare")
        safe_src = _safe_image_src(html_lib.unescape(raw_src or ""), asset_base_url=asset_base_url)
        if safe_src is None:
            return ""
        return (
            tag[: src_match.start()]
            + f'src="{html_lib.escape(safe_src, quote=True)}"'
            + tag[src_match.end() :]
        )

    return IMG_TAG_RE.sub(replacement, rendered)


def _safe_image_src(src: str, *, asset_base_url: str | None) -> str | None:
    try:
        normalized = normalize_figure_asset_path(src)
    except ValueError:
        return None
    if not asset_base_url:
        return normalized
    base = asset_base_url if asset_base_url.endswith("/") else f"{asset_base_url}/"
    return base + quote(normalized, safe="/")


def _parse_evidence_ids(raw: str) -> list[str]:
    ids = [item.strip() for item in raw.replace(";", ",").split(",")]
    return [item for item in ids if item]


def _evidence_badges(evidence_ids: list[str]) -> str:
    if not evidence_ids:
        return ""
    badges = "".join(
        f'<span class="evidence-badge">{html_lib.escape(evidence_id)}</span>'
        for evidence_id in evidence_ids
    )
    return f'<span class="evidence-group">{badges}</span>'


def _link_citations(rendered: str, lookup: dict[str, dict[str, Any]]) -> str:
    matches = list(H2_RE.finditer(rendered))
    if matches:
        parts = [_link_citations_in_chunk(rendered[: matches[0].start()], lookup)]
        for index, match in enumerate(matches):
            next_start = matches[index + 1].start() if index + 1 < len(matches) else len(rendered)
            title_text = html_lib.unescape(TAG_RE.sub("", match.group("title"))).strip().casefold()
            body = rendered[match.end() : next_start]
            if title_text == "references":
                parts.append(rendered[match.start() : next_start])
            else:
                parts.append(match.group(0) + _link_citations_in_chunk(body, lookup))
        return "".join(parts)
    return _link_citations_in_chunk(rendered, lookup)


def _link_citations_in_chunk(rendered: str, lookup: dict[str, dict[str, Any]]) -> str:
    def replacement(match: re.Match[str]) -> str:
        label = f"P{match.group(1)}"
        paper = lookup.get(label)
        if paper is None:
            return match.group(0)
        return _citation_html(label, paper)

    return CITATION_RE.sub(replacement, rendered)


def _citation_html(label: str, paper: dict[str, Any]) -> str:
    safe_label = html_lib.escape(label)
    title = html_lib.escape(_string_value(paper.get("title") or "Untitled paper"))
    authors = html_lib.escape(_authors_text(paper.get("authors")))
    year = html_lib.escape(_string_value(paper.get("year")))
    venue = html_lib.escape(_string_value(paper.get("venue")))
    source = html_lib.escape(_string_value(paper.get("source")))
    doi = html_lib.escape(_string_value(paper.get("doi")))
    url = html_lib.escape(_string_value(paper.get("url")))

    rows = [f"<strong>{title}</strong>"]
    if authors:
        rows.append(f"<span>Authors: {authors}</span>")
    if year:
        rows.append(f"<span>Year: {year}</span>")
    if venue:
        rows.append(f"<span>Venue: {venue}</span>")
    if source:
        rows.append(f"<span>Source: {source}</span>")
    if doi:
        rows.append(f"<span>DOI: {doi}</span>")
    if url:
        rows.append(f"<span>URL: {url}</span>")

    return (
        '<span class="citation" tabindex="0" role="note">'
        f'<span class="citation-label">[{safe_label}]</span>'
        f'<span class="citation-tooltip" role="tooltip">{"".join(rows)}</span>'
        "</span>"
    )


def _mark_verification_blockquotes(rendered: str) -> str:
    def replacement(match: re.Match[str]) -> str:
        body = match.group("body")
        if "Verification summary" not in html_lib.unescape(TAG_RE.sub("", body)):
            return match.group(0)
        return f'<blockquote class="verification-card">{body}</blockquote>'

    return BLOCKQUOTE_RE.sub(replacement, rendered)


def _wrap_h2_sections(rendered: str, *, open_all_sections: bool) -> str:
    matches = list(H2_RE.finditer(rendered))
    if not matches:
        return rendered

    parts = [rendered[: matches[0].start()]]
    for index, match in enumerate(matches):
        next_start = matches[index + 1].start() if index + 1 < len(matches) else len(rendered)
        title_html = match.group("title").strip()
        title_text = html_lib.unescape(TAG_RE.sub("", title_html)).strip()
        body = rendered[match.end() : next_start]
        should_open = open_all_sections or title_text.lower() in DEFAULT_OPEN_SECTIONS
        open_attr = " open" if should_open else ""
        parts.append(
            f'<details class="survey-section"{open_attr}>'
            f"<summary>{title_html}</summary>"
            f'<div class="section-body">{body}</div>'
            "</details>"
        )
    return "".join(parts)


def _authors_text(authors: Any) -> str:
    if isinstance(authors, list):
        return ", ".join(dedupe_authors([_string_value(author) for author in authors if _string_value(author)]))
    return _string_value(authors)


def _string_value(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def _model_dump(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    return value
