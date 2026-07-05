"""Markdown report with inline [n] citations and a verification appendix."""
from __future__ import annotations

from ..schemas import Cards, FigureCollection, OverviewImage, TaxonomyNode, TaxonomyResult, VerifiedSurvey
from ._common import flagged_claims, paragraphs

_STATUS_LABEL = {
    "supported": "supported",
    "partially_supported": "PARTIAL",
    "unsupported": "UNSUPPORTED",
    "overclaim": "OVERCLAIM",
    "uncited": "UNCITED",
    "not_applicable": "",
}


def _cell(text) -> str:
    """Escape a value for a Markdown table cell (pipes/newlines break the row)."""
    return str(text if text is not None else "").replace("|", "\\|").replace("\n", " ")


def _cites(ids: list[str], cite_no: dict[str, int]) -> str:
    nums = [f"[{cite_no[i]}]" for i in ids if i in cite_no]
    return (" " + "".join(nums)) if nums else ""


def _tax_lines(node: TaxonomyNode, depth: int, out: list[str]) -> None:
    out.append(f"{'  ' * depth}- **{node.name}** ({len(node.paper_ids)})")
    for child in node.children:
        _tax_lines(child, depth + 1, out)


def render_markdown(
    *,
    title: str,
    subtitle: str,
    cards: Cards,
    taxonomy: TaxonomyResult,
    verified: VerifiedSurvey,
    evidences: list,
    figures: FigureCollection | None = None,
    overview: OverviewImage | None = None,
) -> str:
    cite_no = {e.evidence_id: i + 1 for i, e in enumerate(evidences)}
    verdict_by_claim = {v.claim_id: v for v in verified.verdicts}
    s = verified.summary

    out: list[str] = [f"# {title}"]
    if subtitle:
        out.append(f"\n*{subtitle}*")

    if overview and overview.image_path:
        out.append("\n![Survey overview figure](" + overview.image_path + ")\n")
        if overview.caption:
            out.append(f"*{overview.caption}*")

    selected_figures = [f for f in (figures.figures if figures else []) if f.selected and f.image_path]
    if selected_figures:
        out.append("\n## Selected Source Figures\n")
        for index, figure in enumerate(selected_figures, start=1):
            caption = _cell(figure.caption or "Selected source figure")
            details = [f"source: {figure.source}", f"paper: {figure.paper_id}"]
            if figure.page is not None:
                details.append(f"p.{figure.page}")
            if figure.section:
                details.append(f"section: {figure.section}")
            out.append(f"![Figure {index}: {caption}]({figure.image_path})\n")
            out.append(f"*Figure {index}. {caption} ({'; '.join(details)}).*")

    out.append("\n## Verification summary\n")
    out.append(
        " · ".join(f"{k}: {v}" for k, v in s.items()) or "no claims"
    )

    if taxonomy.timeline:
        out.append("\n## Timeline\n")
        for t in taxonomy.timeline:
            year = t.year if t.year else "n.d."
            contrib = f" — {t.contribution}" if t.contribution else ""
            out.append(f"- **{year}** {t.title or t.paper_id}{contrib}{_cites(t.evidence_ids, cite_no)}")

    if taxonomy.roots:
        out.append("\n## Taxonomy\n")
        tax_lines: list[str] = []
        for root in taxonomy.roots:
            _tax_lines(root, 0, tax_lines)
        out.extend(tax_lines)

    if cards.cards:
        out.append("\n## Papers\n")
        out.append("| Title | Year | Venue |")
        out.append("| --- | --- | --- |")
        for c in cards.cards:
            out.append(f"| {_cell(c.title)} | {_cell(c.year or '')} | {_cell(c.venue)} |")

    out.append("\n## Survey\n")
    for sec in verified.draft.sections:
        out.append(f"\n### {sec.title or sec.section_id}\n")
        for group in paragraphs(sec.claims):
            parts = []
            for c in group:
                v = verdict_by_claim.get(c.claim_id)
                flag = ""
                if v and v.status in {"unsupported", "overclaim", "uncited", "partially_supported"}:
                    flag = f" `⚠ {_STATUS_LABEL.get(v.status, v.status)}`"
                parts.append(f"{c.sentence}{_cites(c.citations, cite_no)}{flag}")
            out.append(" ".join(parts) + "\n")  # blank line between sub-paragraphs

    # Verification appendix
    flagged = flagged_claims(verified)
    out.append("\n## Appendix: flagged claims\n")
    if flagged:
        for c, v in flagged:
            out.append(f"- **{_STATUS_LABEL.get(v.status, v.status)}** — \"{c.sentence}\" — {v.reason}")
    else:
        out.append("None. Every factual claim is supported by cited evidence.")

    out.append("\n## Appendix: evidence bank\n")
    for e in evidences:
        prov = ", ".join(
            x for x in [
                f"section: {e.section}" if e.section else "",
                f"p.{e.page}" if e.page is not None else "",
                f"offset {e.offset}" if e.offset is not None else "",
                f"doc {e.doc_id}" if e.doc_id else "",
            ] if x
        )
        out.append(f"{cite_no[e.evidence_id]}. `{e.evidence_id}` ({e.claim_type}) — {e.evidence_text} _({prov})_")

    return "\n".join(out) + "\n"
