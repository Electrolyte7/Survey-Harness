"""Self-contained HTML report (inlined CSS/JS, opens offline in any browser).

Everything rendered here derives from the pipeline's JSON artifacts — nothing
is fabricated at render time. The showcase is the verification panel plus the
clickable citations that open an evidence drawer showing the verbatim snippet
and its provenance.
"""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from ..schemas import Cards, Discovery, FigureCollection, OverviewImage, TaxonomyNode, TaxonomyResult, VerifiedSurvey
from ..web.assets import normalize_image_asset_path, resolve_image_asset
from ._common import flagged_claims, paragraphs

_STATUS_META = {
    "supported": ("ok", "Supported"),
    "partially_supported": ("partial", "Partial"),
    "unsupported": ("bad", "Unsupported"),
    "overclaim": ("bad", "Overclaim"),
    "uncited": ("bad", "Uncited"),
    "not_applicable": ("na", "—"),
}

_CSS = """
:root{--paper:#fcfbf8;--ink:#1b1a17;--muted:#6f6a60;--line:#e6e0d3;--accent:#1f5fa8;
--ok:#2f7d55;--okbg:#eef4ef;--warn:#9a6a1c;--warnbg:#f6f0e4;--bad:#b23b32;--badbg:#f8ece9;}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font:19px/1.72 Charter,"Sitka Text",Georgia,Cambria,"Times New Roman",serif;
-webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility}
.wrap{max-width:768px;margin:0 auto;padding:76px 28px 150px}
h1{font:600 41px/1.14 "Iowan Old Style","Palatino Linotype",Palatino,"Book Antiqua",Georgia,Charter,serif;letter-spacing:-0.012em;margin:0 0 12px;text-wrap:balance}
.subtitle{font:italic 400 20px/1.5 "Iowan Old Style","Palatino Linotype",Palatino,"Book Antiqua",Georgia,Charter,serif;color:var(--muted);margin:0 0 30px}
h2{font:600 14px/1.3 "Avenir Next",Avenir,"Segoe UI",-apple-system,BlinkMacSystemFont,"Helvetica Neue",Arial,sans-serif;letter-spacing:0.16em;text-transform:uppercase;color:var(--accent);
margin:60px 0 18px;padding-bottom:9px;border-bottom:1px solid var(--line)}
h3{font:600 23px/1.3 "Iowan Old Style","Palatino Linotype",Palatino,"Book Antiqua",Georgia,Charter,serif;margin:32px 0 8px;letter-spacing:-0.01em}
p{text-wrap:pretty}
.meta{display:flex;flex-wrap:wrap;margin:24px 0 6px;border-top:1.5px solid var(--ink);border-bottom:1px solid var(--line)}
.stat{padding:14px 26px 14px 0;margin-right:0}
.stat b{font:600 27px/1 "Iowan Old Style","Palatino Linotype",Palatino,"Book Antiqua",Georgia,Charter,serif;display:block}
.stat span{font:500 10.5px/1.5 "Avenir Next",Avenir,"Segoe UI",-apple-system,BlinkMacSystemFont,"Helvetica Neue",Arial,sans-serif;letter-spacing:0.11em;text-transform:uppercase;color:var(--muted)}
.panel{margin:14px 0}
.chips{display:flex;flex-wrap:wrap;gap:10px;margin:10px 0}
.pill{font:600 12.5px/1 "Avenir Next",Avenir,"Segoe UI",-apple-system,BlinkMacSystemFont,"Helvetica Neue",Arial,sans-serif;padding:6px 12px;border-radius:2px;background:transparent;border:1px solid var(--line);color:var(--muted)}
.pill.ok{color:var(--ok);border-color:#cfe2d5}.pill.partial{color:var(--warn);border-color:#ead9bd}
.pill.bad{color:var(--bad);border-color:#eecdc7}
.claim{margin:0}
.body{margin:10px 0 24px;line-height:1.82;text-align:justify;hyphens:auto}
.body .claim{margin:0}.body .claim.na{color:inherit;font-style:normal}
.claim.partial .sentence{background:var(--warnbg);box-shadow:inset 0 -0.4em 0 var(--warnbg)}
.claim.bad .sentence{background:var(--badbg)}
.cite{font:600 0.68em/1 "Avenir Next",Avenir,"Segoe UI",-apple-system,BlinkMacSystemFont,"Helvetica Neue",Arial,sans-serif;color:var(--accent);vertical-align:super;cursor:pointer;padding:0 1px}
.cite:hover{text-decoration:underline}
.verdict{font:600 10px/1 "Avenir Next",Avenir,"Segoe UI",-apple-system,BlinkMacSystemFont,"Helvetica Neue",Arial,sans-serif;letter-spacing:0.08em;text-transform:uppercase;padding:1px 6px;margin-left:7px;
border-radius:2px;cursor:help;white-space:nowrap}
.verdict.ok{color:var(--ok)}.verdict.partial{color:var(--warn);background:var(--warnbg)}.verdict.bad{color:var(--bad);background:var(--badbg)}
ol.timeline{list-style:none;padding-left:2px;margin:8px 0}
ol.timeline li{border-left:2px solid var(--line);padding:0 0 16px 22px;position:relative;margin-left:4px}
ol.timeline li:before{content:"";position:absolute;left:-6px;top:8px;width:9px;height:9px;border-radius:50%;background:var(--accent)}
.year{font:600 15px/1 "Avenir Next",Avenir,"Segoe UI",-apple-system,BlinkMacSystemFont,"Helvetica Neue",Arial,sans-serif;color:var(--accent);margin-right:10px}
ul.tax,ul.tax ul{list-style:none;padding-left:20px;margin:6px 0}ul.tax>li{margin:8px 0}
.count{color:var(--muted);font:400 14px/1 "Avenir Next",Avenir,"Segoe UI",-apple-system,BlinkMacSystemFont,"Helvetica Neue",Arial,sans-serif}
.paper-chip{display:inline-block;font:500 12px/1.4 "SF Mono",ui-monospace,"JetBrains Mono",Menlo,Consolas,monospace;background:#f4efe4;border:1px solid var(--line);
border-radius:2px;padding:2px 8px;margin:3px 4px 0 0;color:var(--muted)}
table{border-collapse:collapse;width:100%;font:400 15px/1.5 "Avenir Next",Avenir,"Segoe UI",-apple-system,BlinkMacSystemFont,"Helvetica Neue",Arial,sans-serif;display:block;overflow-x:auto;margin:6px 0}
th{font:600 11px/1.4 "Avenir Next",Avenir,"Segoe UI",-apple-system,BlinkMacSystemFont,"Helvetica Neue",Arial,sans-serif;letter-spacing:0.08em;text-transform:uppercase;color:var(--muted);
text-align:left;padding:8px 14px 8px 0;border-bottom:1.5px solid var(--ink)}
td{padding:9px 14px 9px 0;border-bottom:1px solid var(--line);vertical-align:top}
.figure-block{margin:28px 0 36px}.figure-block img{display:block;max-width:100%;height:auto;border:1px solid var(--line);background:#fff}
.figure-block figcaption{margin-top:8px;color:var(--muted);font:italic 14px/1.5 Charter,"Sitka Text",Georgia,Cambria,"Times New Roman",serif}
.figure-grid{display:grid;grid-template-columns:1fr;gap:24px;margin:12px 0 28px}
details{border:0;border-top:1px solid var(--line);border-radius:0;padding:12px 0;margin:0;background:transparent}
summary{cursor:pointer;font:600 17px/1.4 "Iowan Old Style","Palatino Linotype",Palatino,"Book Antiqua",Georgia,Charter,serif}
.field{margin:6px 0;font-size:16px}.field b{color:var(--muted);font:600 13px/1.5 "Avenir Next",Avenir,"Segoe UI",-apple-system,BlinkMacSystemFont,"Helvetica Neue",Arial,sans-serif;letter-spacing:0.03em}
.insuff{color:var(--warn);font:italic 14px/1.5 Charter,"Sitka Text",Georgia,Cambria,"Times New Roman",serif;margin-top:8px}
.prov{color:var(--muted);font:400 12.5px/1.5 "SF Mono",ui-monospace,"JetBrains Mono",Menlo,Consolas,monospace}
.evkey{font:600 12.5px/1 "SF Mono",ui-monospace,"JetBrains Mono",Menlo,Consolas,monospace;color:var(--accent)}
#drawer{position:fixed;top:0;right:0;height:100%;width:min(440px,92vw);background:#fffdf8;border-left:1px solid var(--line);
box-shadow:-14px 0 40px rgba(40,30,10,.14);transform:translateX(102%);transition:transform .24s ease;padding:28px;overflow-y:auto;z-index:50}
#drawer.open{transform:translateX(0)}
#drawer h4{font:600 17px/1.3 "SF Mono",ui-monospace,"JetBrains Mono",Menlo,Consolas,monospace;margin:0 0 4px;color:var(--accent)}
#drawer .txt{background:var(--paper);border:1px solid var(--line);border-left:3px solid var(--accent);
border-radius:2px;padding:14px 16px;margin:14px 0;font:400 16px/1.6 Charter,"Sitka Text",Georgia,Cambria,"Times New Roman",serif;white-space:pre-wrap}
#drawer .close{float:right;cursor:pointer;border:none;background:none;font-size:24px;color:var(--muted);line-height:1}
footer{margin-top:52px;color:var(--muted);font:italic 14px/1.6 Charter,"Sitka Text",Georgia,Cambria,"Times New Roman",serif;border-top:1px solid var(--line);padding-top:16px}
/* Download-as-PDF button (screen only; hidden when printing) */
#pdf-btn{position:fixed;top:22px;right:22px;z-index:40;font:600 12.5px/1 "Avenir Next",Avenir,"Segoe UI",-apple-system,BlinkMacSystemFont,"Helvetica Neue",Arial,sans-serif;
letter-spacing:.05em;color:#fff;background:var(--accent);border:none;border-radius:4px;padding:10px 15px;cursor:pointer;display:inline-flex;align-items:center;gap:7px;
box-shadow:0 2px 12px rgba(31,95,168,.30);transition:transform .12s ease,box-shadow .12s ease}
#pdf-btn:hover{transform:translateY(-1px);box-shadow:0 5px 18px rgba(31,95,168,.4)}
#pdf-btn:active{transform:translateY(0)}
#pdf-btn svg{width:14px;height:14px}
@media(max-width:520px){#pdf-btn{top:auto;bottom:18px;right:18px}}
/* A4 print / PDF layout: full-width page, expanded sections, clean pagination */
@media print{
@page{size:A4;margin:18mm 16mm}
html,body{background:#fff}
body{font-size:10.5pt;line-height:1.5;-webkit-print-color-adjust:exact;print-color-adjust:exact}
.wrap{max-width:none;margin:0;padding:0}
#pdf-btn,.no-print{display:none!important}
#drawer{display:none!important}
h1{font-size:23pt;margin:0 0 6pt}
.subtitle{font-size:12.5pt;margin:0 0 16pt}
h2{font-size:10.5pt;margin:20pt 0 8pt}
h3{font-size:13.5pt;margin:14pt 0 5pt}
.stat b{font-size:16pt}
.meta{margin:14pt 0 4pt}
h1,h2,h3,summary{page-break-after:avoid;break-after:avoid-page}
.stat,tr,ol.timeline li,.claim,.field,.pill,summary{page-break-inside:avoid;break-inside:avoid}
.body{orphans:3;widows:3;font-size:10.5pt}
table{display:table;width:100%;overflow:visible;font-size:9pt;table-layout:auto}
thead{display:table-header-group}
.paper-chip{font-size:8.5pt}
details{page-break-inside:auto;border-top:1px solid var(--line)}
.cite{cursor:default}
footer{margin-top:20pt}
}
"""

_JS = """
const EV=window.__EVIDENCE__||{};
function openDrawer(id){const e=EV[id];if(!e)return;const d=document.getElementById('drawer');
d.querySelector('#dr-title').textContent='['+e.n+'] '+(e.paper_id||'');
d.querySelector('#dr-sub').textContent=(e.title||'')+' · '+(e.claim_type||'');
d.querySelector('#dr-text').textContent=e.text||'';
d.querySelector('#dr-prov').textContent=[e.section?('section: '+e.section):'',
(e.page!=null?('p.'+e.page):''),(e.offset!=null?('offset '+e.offset):''),
(e.doc_id?('doc '+e.doc_id):''),('score '+(e.score!=null?e.score.toFixed(2):'n/a'))]
.filter(Boolean).join('  ·  ');
d.classList.add('open');}
function closeDrawer(){document.getElementById('drawer').classList.remove('open');}
document.addEventListener('click',function(ev){
 if(ev.target.classList&&ev.target.classList.contains('cite')){openDrawer(ev.target.dataset.ev);}
});
document.addEventListener('keydown',e=>{if(e.key==='Escape')closeDrawer();});
function downloadPdf(){window.print();}
// Expand every collapsed <details> (paper cards, evidence bank) before printing
// so they appear in the PDF, then restore them afterwards. Fires for the button
// and for Ctrl/Cmd+P alike.
var _pdfReopen=[];
window.addEventListener('beforeprint',function(){
 closeDrawer();
 _pdfReopen=Array.prototype.slice.call(document.querySelectorAll('details:not([open])'));
 _pdfReopen.forEach(function(d){d.open=true;});
});
window.addEventListener('afterprint',function(){
 _pdfReopen.forEach(function(d){d.open=false;});_pdfReopen=[];
});
"""


# Floating button that triggers the browser's print-to-PDF (A4 via @page). Kept
# self-contained: an inline SVG download glyph, no external asset or JS library.
_PDF_BUTTON = (
    "<button id='pdf-btn' onclick='downloadPdf()' "
    "title='Download this report as an A4 PDF — opens the print dialog; choose “Save as PDF”'>"
    "<svg viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2.2' "
    "stroke-linecap='round' stroke-linejoin='round'>"
    "<path d='M12 3v12'/><path d='M7 10l5 5 5-5'/><path d='M5 21h14'/></svg>"
    "Download PDF</button>"
)


def _esc(text: Any) -> str:
    return html.escape(str(text if text is not None else ""))


def _cite_chips(evidence_ids: list[str], cite_no: dict[str, int]) -> str:
    chips = []
    for eid in evidence_ids:
        n = cite_no.get(eid)
        if n is not None:
            chips.append(f'<sup class="cite" data-ev="{_esc(eid)}">[{n}]</sup>')
    return "".join(chips)


def _render_tax_node(node: TaxonomyNode, cite_no: dict[str, int]) -> str:
    papers = "".join(f'<span class="paper-chip">{_esc(p)}</span>' for p in node.paper_ids)
    children = ""
    if node.children:
        children = "<ul>" + "".join(_render_tax_node(c, cite_no) for c in node.children) + "</ul>"
    return (
        f"<li><b>{_esc(node.name)}</b> <span class='count'>({len(node.paper_ids)})</span>"
        f"<div>{papers}</div>{children}</li>"
    )


def render_html(
    *,
    title: str,
    subtitle: str,
    discovery: Discovery,
    cards: Cards,
    taxonomy: TaxonomyResult,
    verified: VerifiedSurvey,
    evidences: list,
    figures: FigureCollection | None = None,
    overview: OverviewImage | None = None,
    output_dir: Path | None = None,
) -> str:
    cite_no = {e.evidence_id: i + 1 for i, e in enumerate(evidences)}
    verdict_by_claim = {v.claim_id: v for v in verified.verdicts}
    labels_by_paper = {lab.paper_id: lab for lab in taxonomy.labels}
    ref_by_id = {p.paper_id: p for p in discovery.papers}
    flagged_list = flagged_claims(verified)

    # JS evidence payload
    ev_payload = {
        e.evidence_id: {
            "n": cite_no[e.evidence_id],
            "paper_id": e.paper_id,
            "title": next((p.title for p in discovery.papers if p.paper_id == e.paper_id), ""),
            "claim_type": e.claim_type,
            "section": e.section,
            "page": e.page,
            "offset": e.offset,
            "doc_id": e.doc_id,
            "score": e.score,
            "text": e.evidence_text,
        }
        for e in evidences
    }

    p: list[str] = []
    p.append("<!doctype html><html lang='en'><head><meta charset='utf-8'>")
    p.append("<meta name='viewport' content='width=device-width,initial-scale=1'>")
    p.append(f"<title>{_esc(title)}</title><style>{_CSS}</style></head><body>")
    p.append(_PDF_BUTTON)
    p.append("<div class='wrap'>")

    # Header + stats
    p.append(f"<h1>{_esc(title)}</h1>")
    if subtitle:
        p.append(f"<p class='subtitle'>{_esc(subtitle)}</p>")
    s = verified.summary
    total_claims = sum(s.values()) if s else 0
    flagged = len(flagged_list)  # matches the "needing attention" list exactly
    p.append("<div class='meta'>")
    p.append(f"<div class='stat'><b>{len(discovery.papers)}</b><span>papers</span></div>")
    p.append(f"<div class='stat'><b>{len(evidences)}</b><span>evidence</span></div>")
    p.append(f"<div class='stat'><b>{total_claims}</b><span>claims</span></div>")
    p.append(f"<div class='stat'><b>{s.get('supported',0)}</b><span>supported</span></div>")
    p.append(f"<div class='stat'><b>{flagged}</b><span>flagged</span></div>")
    p.append("</div>")

    overview_html = _render_overview_image(overview, output_dir)
    if overview_html:
        p.append(overview_html)

    # Verification panel
    p.append("<h2>Verification</h2><div class='panel'>")
    p.append("<div class='chips'>")
    for status in ["supported", "partially_supported", "unsupported", "overclaim", "uncited", "not_applicable"]:
        if s.get(status):
            cls, label = _STATUS_META[status]
            p.append(f"<span class='pill {cls}'>{label}: {s[status]}</span>")
    p.append("</div>")
    if flagged_list:
        p.append("<h3>Claims needing attention</h3>")
        for c, v in flagged_list:
            cls, label = _STATUS_META.get(v.status, ("bad", v.status))
            p.append(
                f"<p class='claim {cls}'><span class='sentence'>{_esc(c.sentence)}</span>"
                f"<span class='verdict {cls}' title='{_esc(v.reason)}'>{_esc(label)}</span></p>"
            )
    else:
        p.append("<p class='prov'>No unsupported or overclaimed statements detected.</p>")
    p.append("</div>")

    # Timeline
    if taxonomy.timeline:
        p.append("<h2>Timeline</h2><ol class='timeline'>")
        for t in taxonomy.timeline:
            year = t.year if t.year else "n.d."
            contrib = f" — {_esc(t.contribution)}" if t.contribution else ""
            chips = _cite_chips(t.evidence_ids, cite_no)
            p.append(
                f"<li><span class='year'>{_esc(year)}</span><b>{_esc(t.title or t.paper_id)}</b>{contrib}{chips}</li>"
            )
        p.append("</ol>")

    # Taxonomy
    if taxonomy.roots:
        p.append("<h2>Taxonomy</h2><ul class='tax'>")
        for root in taxonomy.roots:
            p.append(_render_tax_node(root, cite_no))
        p.append("</ul>")

    figures_html = _render_selected_figures(figures, output_dir)
    if figures_html:
        p.append(figures_html)

    # Comparison table (Year + Citations columns surface the recency/quality signals)
    if cards.cards:
        p.append(
            "<h2>Papers</h2><table><thead><tr><th>Title</th><th>Year</th><th>Source</th>"
            "<th>Citations</th><th>Venue</th><th>Categories</th></tr></thead><tbody>"
        )
        for c in cards.cards:
            lab = labels_by_paper.get(c.paper_id)
            cats = ", ".join(lab.function) if lab and lab.function else ""
            ref = ref_by_id.get(c.paper_id)
            src = _esc(ref.source) if ref else ""
            cites = str(ref.citation_count) if ref and ref.citation_count is not None else "—"
            p.append(
                f"<tr><td>{_esc(c.title)}</td><td>{_esc(c.year or '')}</td><td>{src}</td>"
                f"<td>{cites}</td><td>{_esc(c.venue)}</td><td>{_esc(cats)}</td></tr>"
            )
        p.append("</tbody></table>")

    # Body sections
    p.append("<h2>Survey</h2>")
    for sec in verified.draft.sections:
        p.append(f"<h3>{_esc(sec.title or sec.section_id)}</h3>")
        if not sec.claims:
            continue
        # Sentences flow within each paragraph (coherent prose); the section is
        # split into a few sub-paragraphs so it isn't one undivided block. Each
        # sentence still carries its own citations and verification styling.
        for group in paragraphs(sec.claims):
            p.append("<p class='body'>")
            for c in group:
                v = verdict_by_claim.get(c.claim_id)
                status = v.status if v else ("not_applicable" if c.is_speculation else "uncited")
                cls, label = _STATUS_META.get(status, ("na", status))
                chips = _cite_chips(c.citations, cite_no)
                badge = ""
                if status not in {"supported", "not_applicable"} and v:
                    badge = f"<span class='verdict {cls}' title='{_esc(v.reason)}'>{_esc(label)}</span>"
                p.append(
                    f"<span class='claim {cls}'><span class='sentence'>{_esc(c.sentence)}</span>{chips}{badge}</span> "
                )
            p.append("</p>")

    # Paper cards
    if cards.cards:
        p.append("<h2>Paper Cards</h2>")
        card_fields = [
            ("task", "Task"), ("core_idea", "Core idea"), ("method", "Method"),
            ("architecture", "Architecture"), ("training_objective", "Training objective"),
            ("data_or_env", "Data / environment"), ("evaluation", "Evaluation"),
            ("main_results", "Main results"), ("limitations", "Limitations"),
            ("relation_prior", "Relation to prior work"), ("relation_future", "Relation to future work"),
        ]
        for c in cards.cards:
            p.append(f"<details><summary>{_esc(c.title)} ({_esc(c.year or 'n.d.')})</summary>")
            for key, label in card_fields:
                val = getattr(c, key, "")
                if val:
                    p.append(f"<div class='field'><b>{label}:</b> {_esc(val)}</div>")
            p.append(f"<div class='field'><b>Evidence:</b> {_cite_chips(c.evidence_ids, cite_no)}</div>")
            if c.insufficient_evidence:
                p.append(f"<div class='insuff'>Insufficient evidence for: {_esc(', '.join(c.insufficient_evidence))}</div>")
            p.append("</details>")

    # Evidence appendix
    p.append("<h2>Evidence Bank</h2><details><summary>All evidence with provenance</summary>")
    for e in evidences:
        prov = " · ".join(
            x for x in [
                f"section: {_esc(e.section)}" if e.section else "",
                f"p.{e.page}" if e.page is not None else "",
                f"offset {e.offset}" if e.offset is not None else "",
                f"doc {_esc(e.doc_id)}" if e.doc_id else "",
            ] if x
        )
        p.append(
            f"<div class='field'><span class='evkey'>[{cite_no[e.evidence_id]}] {_esc(e.evidence_id)}</span> "
            f"({_esc(e.claim_type)})<br>{_esc(e.evidence_text)}<br><span class='prov'>{prov}</span></div>"
        )
    p.append("</details>")

    p.append(
        "<footer>Generated by the Evidence-Grounded Survey Harness. "
        "Every factual sentence is bound to evidence; click any [n] to inspect the source snippet and its provenance.</footer>"
    )
    p.append("</div>")

    # Drawer + data + JS
    p.append(
        "<div id='drawer'><button class='close' onclick='closeDrawer()'>×</button>"
        "<h4 id='dr-title'></h4><div id='dr-sub' class='prov'></div>"
        "<div id='dr-text' class='txt'></div><div id='dr-prov' class='prov'></div></div>"
    )
    # Escape <, >, & so evidence text containing "</script>" can't break out of
    # the <script> tag (these are valid JSON string escapes).
    ev_json = (
        json.dumps(ev_payload, ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        # U+2028/U+2029 are valid in JSON strings but are line terminators in
        # pre-ES2019 JS, which would abort the inline <script>.
        .replace(" ", "\\u2028")
        .replace(" ", "\\u2029")
    )
    p.append("<script>window.__EVIDENCE__=" + ev_json + ";</script>")
    p.append("<script>" + _JS + "</script>")
    p.append("</body></html>")
    return "".join(p)


def _render_overview_image(overview: OverviewImage | None, output_dir: Path | None) -> str:
    if not overview or not overview.image_path or not overview.caption:
        return ""
    src = _safe_image_src(overview.image_path, output_dir)
    if src is None:
        return ""
    return (
        "<figure class='figure-block'>"
        f"<img src='{_esc(src)}' alt='Survey overview visual abstract'>"
        f"<figcaption>{_esc(overview.caption)}</figcaption>"
        "</figure>"
    )


def _render_selected_figures(figures: FigureCollection | None, output_dir: Path | None) -> str:
    if not figures:
        return ""
    blocks = []
    for figure in figures.figures:
        if not figure.selected:
            continue
        src = _safe_image_src(figure.image_path, output_dir)
        if src is None:
            continue
        caption = figure.caption or f"Figure from {figure.paper_id}"
        blocks.append(
            "<figure class='figure-block'>"
            f"<img src='{_esc(src)}' alt='{_esc(caption)}'>"
            f"<figcaption>{_esc(caption)}</figcaption>"
            "</figure>"
        )
    if not blocks:
        return ""
    return "<h2>Representative Figures</h2><div class='figure-grid'>" + "".join(blocks) + "</div>"


def _safe_image_src(src: str, output_dir: Path | None) -> str | None:
    try:
        normalized = normalize_image_asset_path(src)
        if output_dir is not None:
            resolve_image_asset(output_dir, normalized)
        return normalized
    except (OSError, ValueError):
        return None
