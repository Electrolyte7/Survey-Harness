"""Self-contained HTML report (inlined CSS/JS, opens offline in any browser).

Everything rendered here derives from the pipeline's JSON artifacts — nothing
is fabricated at render time. The showcase is the verification panel plus the
clickable citations that open an evidence drawer showing the verbatim snippet
and its provenance.
"""
from __future__ import annotations

import html
import json
from typing import Any

from ..schemas import Cards, Discovery, TaxonomyNode, TaxonomyResult, VerifiedSurvey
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
:root{--bg:#fbfbfd;--fg:#1a1a2e;--muted:#6b7280;--card:#fff;--line:#e5e7eb;--accent:#4f46e5;
--ok:#059669;--okbg:#ecfdf5;--partial:#b45309;--partialbg:#fffbeb;--bad:#dc2626;--badbg:#fef2f2;}
@media(prefers-color-scheme:dark){:root{--bg:#0f1117;--fg:#e5e7eb;--muted:#9ca3af;--card:#171923;
--line:#2a2f3a;--accent:#818cf8;--okbg:#052e22;--partialbg:#2a2008;--badbg:#2a1010;}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:16px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
.wrap{max-width:900px;margin:0 auto;padding:32px 20px 120px}
h1{font-size:30px;line-height:1.2;margin:0 0 6px}h2{font-size:22px;margin:38px 0 12px;
padding-bottom:6px;border-bottom:2px solid var(--line)}h3{font-size:17px;margin:18px 0 6px}
.subtitle{color:var(--muted);font-size:18px;margin:0 0 18px}
.meta{display:flex;flex-wrap:wrap;gap:10px;margin:16px 0}
.stat{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px 14px}
.stat b{font-size:20px;display:block}.stat span{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.04em}
.panel{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px;margin:14px 0}
.chips{display:flex;flex-wrap:wrap;gap:8px}
.pill{border-radius:999px;padding:3px 11px;font-size:13px;font-weight:600;border:1px solid transparent}
.pill.ok{color:var(--ok);background:var(--okbg)}.pill.partial{color:var(--partial);background:var(--partialbg)}
.pill.bad{color:var(--bad);background:var(--badbg)}.pill.na{color:var(--muted);background:transparent;border-color:var(--line)}
.claim{margin:2px 0;padding:2px 0}
.claim.na{color:var(--muted);font-style:italic}
.claim.partial .sentence{background:var(--partialbg);box-shadow:inset 0 -2px 0 var(--partial)}
.claim.bad .sentence{background:var(--badbg);box-shadow:inset 0 -2px 0 var(--bad)}
/* Survey body: sentence-level claims flow together as a coherent paragraph. */
.body{margin:8px 0 22px;line-height:1.9;text-align:justify}
.body .claim{margin:0;padding:0}
.body .verdict{margin:0 6px 0 2px}
/* Transition/framing sentences read as normal prose inline (not muted italic),
   so only genuinely problematic sentences stand out. */
.body .claim.na{color:inherit;font-style:normal}
.cite{color:var(--accent);cursor:pointer;font-weight:700;font-size:.72em;vertical-align:super;
padding:0 2px;user-select:none}.cite:hover{text-decoration:underline}
.verdict{font-size:11px;font-weight:700;border-radius:6px;padding:1px 6px;margin-left:6px;cursor:help;white-space:nowrap}
.verdict.ok{color:var(--ok);background:var(--okbg)}.verdict.partial{color:var(--partial);background:var(--partialbg)}
.verdict.bad{color:var(--bad);background:var(--badbg)}
table{border-collapse:collapse;width:100%;font-size:14px;display:block;overflow-x:auto}
th,td{border:1px solid var(--line);padding:7px 10px;text-align:left;vertical-align:top}
th{background:var(--card)}
ol.timeline{list-style:none;padding-left:0}ol.timeline li{border-left:2px solid var(--line);
padding:0 0 14px 18px;position:relative;margin-left:6px}
ol.timeline li:before{content:"";position:absolute;left:-7px;top:4px;width:12px;height:12px;
border-radius:50%;background:var(--accent)}
.year{font-weight:700;color:var(--accent);margin-right:8px}
ul.tax,ul.tax ul{list-style:none;padding-left:18px}ul.tax>li{margin:6px 0}
.count{color:var(--muted);font-size:13px}
.paper-chip{display:inline-block;font-size:12px;background:var(--bg);border:1px solid var(--line);
border-radius:6px;padding:1px 7px;margin:2px 3px 0 0;color:var(--muted)}
details{border:1px solid var(--line);border-radius:10px;padding:8px 14px;margin:8px 0;background:var(--card)}
summary{cursor:pointer;font-weight:600}
.field{margin:4px 0}.field b{color:var(--muted);font-weight:600}
.insuff{color:var(--partial);font-size:13px;margin-top:6px}
.prov{color:var(--muted);font-size:12px}
#drawer{position:fixed;top:0;right:0;height:100%;width:min(420px,92vw);background:var(--card);
border-left:1px solid var(--line);box-shadow:-8px 0 24px rgba(0,0,0,.15);transform:translateX(102%);
transition:transform .2s ease;padding:22px;overflow-y:auto;z-index:50}
#drawer.open{transform:translateX(0)}
#drawer h4{margin:0 0 4px}#drawer .txt{background:var(--bg);border:1px solid var(--line);
border-radius:8px;padding:12px;margin:10px 0;white-space:pre-wrap}
#drawer .close{float:right;cursor:pointer;border:none;background:none;font-size:22px;color:var(--muted)}
.evkey{font-family:ui-monospace,monospace;font-size:12px;color:var(--accent)}
footer{margin-top:40px;color:var(--muted);font-size:13px;border-top:1px solid var(--line);padding-top:14px}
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
"""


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
    p.append(f"<title>{_esc(title)}</title><style>{_CSS}</style></head><body><div class='wrap'>")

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
