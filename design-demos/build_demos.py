"""Build 3 restyled variants of the survey report over the SAME real content.

Reads outputs/report.html, keeps the entire body/markup/JS, and swaps only the
<style> block with three distinct design systems, so the user compares real
visuals (not mockups). The chosen one gets baked into render/html.py.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "outputs" / "report.html"
OUT = Path(__file__).resolve().parent

FONTS = {
    "serif_display": '"Iowan Old Style","Palatino Linotype",Palatino,"Book Antiqua",Georgia,Charter,serif',
    "serif_body": 'Charter,"Sitka Text",Georgia,Cambria,"Times New Roman",serif',
    "sans": '"Avenir Next",Avenir,"Segoe UI",-apple-system,BlinkMacSystemFont,"Helvetica Neue",Arial,sans-serif',
    "mono": '"SF Mono",ui-monospace,"JetBrains Mono",Menlo,Consolas,monospace',
}

# --------------------------------------------------------------------------- A
# Academic — light, serif reading column, scholarly blue-ink citations (Distill/journal)
THEME_ACADEMIC = f"""
:root{{--paper:#fcfbf8;--ink:#1b1a17;--muted:#6f6a60;--line:#e6e0d3;--accent:#1f5fa8;
--ok:#2f7d55;--okbg:#eef4ef;--warn:#9a6a1c;--warnbg:#f6f0e4;--bad:#b23b32;--badbg:#f8ece9;}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--paper);color:var(--ink);font:19px/1.72 {FONTS['serif_body']};
-webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility}}
.wrap{{max-width:768px;margin:0 auto;padding:76px 28px 150px}}
h1{{font:600 41px/1.14 {FONTS['serif_display']};letter-spacing:-0.012em;margin:0 0 12px;text-wrap:balance}}
.subtitle{{font:italic 400 20px/1.5 {FONTS['serif_display']};color:var(--muted);margin:0 0 30px}}
h2{{font:600 14px/1.3 {FONTS['sans']};letter-spacing:0.16em;text-transform:uppercase;color:var(--accent);
margin:60px 0 18px;padding-bottom:9px;border-bottom:1px solid var(--line)}}
h3{{font:600 23px/1.3 {FONTS['serif_display']};margin:32px 0 8px;letter-spacing:-0.01em}}
p{{text-wrap:pretty}}
.meta{{display:flex;flex-wrap:wrap;margin:24px 0 6px;border-top:1.5px solid var(--ink);border-bottom:1px solid var(--line)}}
.stat{{padding:14px 26px 14px 0;margin-right:0}}
.stat b{{font:600 27px/1 {FONTS['serif_display']};display:block}}
.stat span{{font:500 10.5px/1.5 {FONTS['sans']};letter-spacing:0.11em;text-transform:uppercase;color:var(--muted)}}
.panel{{margin:14px 0}}
.chips{{display:flex;flex-wrap:wrap;gap:10px;margin:10px 0}}
.pill{{font:600 12.5px/1 {FONTS['sans']};padding:6px 12px;border-radius:2px;background:transparent;border:1px solid var(--line);color:var(--muted)}}
.pill.ok{{color:var(--ok);border-color:#cfe2d5}}.pill.partial{{color:var(--warn);border-color:#ead9bd}}
.pill.bad{{color:var(--bad);border-color:#eecdc7}}
.claim{{margin:0}}
.body{{margin:10px 0 24px;line-height:1.82;text-align:justify;hyphens:auto}}
.body .claim{{margin:0}}.body .claim.na{{color:inherit;font-style:normal}}
.claim.partial .sentence{{background:var(--warnbg);box-shadow:inset 0 -0.4em 0 var(--warnbg)}}
.claim.bad .sentence{{background:var(--badbg)}}
.cite{{font:600 0.68em/1 {FONTS['sans']};color:var(--accent);vertical-align:super;cursor:pointer;padding:0 1px}}
.cite:hover{{text-decoration:underline}}
.verdict{{font:600 10px/1 {FONTS['sans']};letter-spacing:0.08em;text-transform:uppercase;padding:1px 6px;margin-left:7px;
border-radius:2px;cursor:help;white-space:nowrap}}
.verdict.ok{{color:var(--ok)}}.verdict.partial{{color:var(--warn);background:var(--warnbg)}}.verdict.bad{{color:var(--bad);background:var(--badbg)}}
ol.timeline{{list-style:none;padding-left:2px;margin:8px 0}}
ol.timeline li{{border-left:2px solid var(--line);padding:0 0 16px 22px;position:relative;margin-left:4px}}
ol.timeline li:before{{content:"";position:absolute;left:-6px;top:8px;width:9px;height:9px;border-radius:50%;background:var(--accent)}}
.year{{font:600 15px/1 {FONTS['sans']};color:var(--accent);margin-right:10px}}
ul.tax,ul.tax ul{{list-style:none;padding-left:20px;margin:6px 0}}ul.tax>li{{margin:8px 0}}
.count{{color:var(--muted);font:400 14px/1 {FONTS['sans']}}}
.paper-chip{{display:inline-block;font:500 12px/1.4 {FONTS['mono']};background:#f4efe4;border:1px solid var(--line);
border-radius:2px;padding:2px 8px;margin:3px 4px 0 0;color:var(--muted)}}
table{{border-collapse:collapse;width:100%;font:400 15px/1.5 {FONTS['sans']};display:block;overflow-x:auto;margin:6px 0}}
th{{font:600 11px/1.4 {FONTS['sans']};letter-spacing:0.08em;text-transform:uppercase;color:var(--muted);
text-align:left;padding:8px 14px 8px 0;border-bottom:1.5px solid var(--ink)}}
td{{padding:9px 14px 9px 0;border-bottom:1px solid var(--line);vertical-align:top}}
details{{border:0;border-top:1px solid var(--line);border-radius:0;padding:12px 0;margin:0;background:transparent}}
summary{{cursor:pointer;font:600 17px/1.4 {FONTS['serif_display']}}}
.field{{margin:6px 0;font-size:16px}}.field b{{color:var(--muted);font:600 13px/1.5 {FONTS['sans']};letter-spacing:0.03em}}
.insuff{{color:var(--warn);font:italic 14px/1.5 {FONTS['serif_body']};margin-top:8px}}
.prov{{color:var(--muted);font:400 12.5px/1.5 {FONTS['mono']}}}
.evkey{{font:600 12.5px/1 {FONTS['mono']};color:var(--accent)}}
#drawer{{position:fixed;top:0;right:0;height:100%;width:min(440px,92vw);background:#fffdf8;border-left:1px solid var(--line);
box-shadow:-14px 0 40px rgba(40,30,10,.14);transform:translateX(102%);transition:transform .24s ease;padding:28px;overflow-y:auto;z-index:50}}
#drawer.open{{transform:translateX(0)}}
#drawer h4{{font:600 17px/1.3 {FONTS['mono']};margin:0 0 4px;color:var(--accent)}}
#drawer .txt{{background:var(--paper);border:1px solid var(--line);border-left:3px solid var(--accent);
border-radius:2px;padding:14px 16px;margin:14px 0;font:400 16px/1.6 {FONTS['serif_body']};white-space:pre-wrap}}
#drawer .close{{float:right;cursor:pointer;border:none;background:none;font-size:24px;color:var(--muted);line-height:1}}
footer{{margin-top:52px;color:var(--muted);font:italic 14px/1.6 {FONTS['serif_body']};border-top:1px solid var(--line);padding-top:16px}}
"""

# --------------------------------------------------------------------------- B
# Ink & Vellum — warm parchment, oxblood accent, small-caps labels, drop-cap (fine press)
THEME_VELLUM = f"""
:root{{--paper:#f3ecda;--ink:#2b2620;--muted:#786e5b;--line:#ddd0b4;--accent:#8c2f28;--accent2:#6b5836;
--ok:#5c6f3a;--okbg:#eae7cf;--warn:#9a6a1c;--warnbg:#efe4c7;--bad:#8c2f28;--badbg:#eeddd3;}}
*{{box-sizing:border-box}}
body{{margin:0;color:var(--ink);font:19px/1.75 {FONTS['serif_body']};-webkit-font-smoothing:antialiased;
background:var(--paper);
background-image:radial-gradient(circle at 20% 10%,rgba(140,47,40,.03),transparent 60%),radial-gradient(circle at 90% 80%,rgba(107,88,54,.04),transparent 55%);}}
.wrap{{max-width:780px;margin:0 auto;padding:80px 32px 150px}}
h1{{font:600 44px/1.12 {FONTS['serif_display']};letter-spacing:-0.015em;margin:0 0 14px;text-wrap:balance}}
.subtitle{{font:italic 400 21px/1.5 {FONTS['serif_display']};color:var(--accent2);margin:0 0 34px}}
h2{{font:600 15px/1.3 {FONTS['sans']};letter-spacing:0.22em;text-transform:uppercase;color:var(--accent);
margin:64px 0 20px;padding-bottom:0;border:0;position:relative}}
h2:after{{content:"";display:block;width:44px;height:2px;background:var(--accent);margin-top:10px}}
h3{{font:600 25px/1.3 {FONTS['serif_display']};margin:34px 0 8px;color:var(--ink)}}
p{{text-wrap:pretty}}
.meta{{display:flex;flex-wrap:wrap;gap:34px;margin:26px 0 8px;padding:18px 0;border-top:2px solid var(--accent);border-bottom:1px solid var(--line)}}
.stat b{{font:600 30px/1 {FONTS['serif_display']};display:block;color:var(--accent)}}
.stat span{{font:600 10.5px/1.5 {FONTS['sans']};letter-spacing:0.14em;text-transform:uppercase;color:var(--muted)}}
.panel{{margin:14px 0}}
.chips{{display:flex;flex-wrap:wrap;gap:10px;margin:10px 0}}
.pill{{font:600 12px/1 {FONTS['sans']};letter-spacing:0.06em;text-transform:uppercase;padding:6px 13px;border-radius:999px;background:transparent;border:1px solid var(--line);color:var(--muted)}}
.pill.ok{{color:var(--ok);border-color:#c9c69f}}.pill.partial{{color:var(--warn);border-color:#e0cfa5}}.pill.bad{{color:var(--bad);border-color:#e0c2b2}}
.claim{{margin:0}}
.body{{margin:12px 0 26px;line-height:1.85;text-align:justify;hyphens:auto}}
.body .claim{{margin:0}}.body .claim.na{{color:inherit;font-style:normal}}
h3 + .body:first-letter{{initial-letter:2.4;font-family:{FONTS['serif_display']};font-weight:600;color:var(--accent);margin-right:8px}}
.claim.partial .sentence{{background:var(--warnbg)}}.claim.bad .sentence{{background:var(--badbg);box-shadow:inset 0 -0.35em 0 var(--badbg)}}
.cite{{font:600 0.7em/1 {FONTS['sans']};color:var(--accent);vertical-align:super;cursor:pointer;padding:0 1px}}
.cite:hover{{color:#6b201b}}
.verdict{{font:600 9.5px/1 {FONTS['sans']};letter-spacing:0.1em;text-transform:uppercase;padding:2px 7px;margin-left:7px;border-radius:999px;cursor:help;white-space:nowrap}}
.verdict.ok{{color:var(--ok)}}.verdict.partial{{color:var(--warn);background:var(--warnbg)}}.verdict.bad{{color:#fff;background:var(--accent)}}
ol.timeline{{list-style:none;padding-left:2px;margin:10px 0}}
ol.timeline li{{border-left:2px solid var(--line);padding:0 0 18px 24px;position:relative;margin-left:6px}}
ol.timeline li:before{{content:"";position:absolute;left:-7px;top:8px;width:11px;height:11px;border-radius:50%;background:var(--paper);border:2.5px solid var(--accent)}}
.year{{font:600 16px/1 {FONTS['serif_display']};color:var(--accent);margin-right:10px}}
ul.tax,ul.tax ul{{list-style:none;padding-left:22px;margin:6px 0}}ul.tax>li{{margin:9px 0}}
.count{{color:var(--muted);font:italic 15px/1 {FONTS['serif_body']}}}
.paper-chip{{display:inline-block;font:500 12px/1.4 {FONTS['mono']};background:rgba(255,255,255,.4);border:1px solid var(--line);border-radius:3px;padding:2px 8px;margin:3px 4px 0 0;color:var(--accent2)}}
table{{border-collapse:collapse;width:100%;font:400 15px/1.5 {FONTS['sans']};display:block;overflow-x:auto;margin:6px 0}}
th{{font:600 10.5px/1.4 {FONTS['sans']};letter-spacing:0.12em;text-transform:uppercase;color:var(--accent);text-align:left;padding:9px 14px 9px 0;border-bottom:2px solid var(--accent)}}
td{{padding:10px 14px 10px 0;border-bottom:1px solid var(--line);vertical-align:top}}
details{{border:0;border-top:1px solid var(--line);padding:14px 0;margin:0;background:transparent}}
summary{{cursor:pointer;font:600 18px/1.4 {FONTS['serif_display']}}}
.field{{margin:6px 0;font-size:16px}}.field b{{color:var(--accent2);font:600 12px/1.5 {FONTS['sans']};letter-spacing:0.08em;text-transform:uppercase}}
.insuff{{color:var(--warn);font:italic 14px/1.5 {FONTS['serif_body']};margin-top:8px}}
.prov{{color:var(--muted);font:400 12.5px/1.5 {FONTS['mono']}}}
.evkey{{font:600 12.5px/1 {FONTS['mono']};color:var(--accent)}}
#drawer{{position:fixed;top:0;right:0;height:100%;width:min(450px,92vw);background:#f7f1e2;border-left:2px solid var(--accent);
box-shadow:-16px 0 44px rgba(60,40,20,.18);transform:translateX(102%);transition:transform .24s ease;padding:30px;overflow-y:auto;z-index:50}}
#drawer.open{{transform:translateX(0)}}
#drawer h4{{font:600 16px/1.3 {FONTS['mono']};margin:0 0 4px;color:var(--accent)}}
#drawer .txt{{background:rgba(255,255,255,.5);border-left:3px solid var(--accent);padding:14px 16px;margin:14px 0;font:400 16px/1.62 {FONTS['serif_body']};white-space:pre-wrap}}
#drawer .close{{float:right;cursor:pointer;border:none;background:none;font-size:24px;color:var(--muted);line-height:1}}
footer{{margin-top:54px;color:var(--muted);font:italic 14px/1.6 {FONTS['serif_body']};border-top:1px solid var(--line);padding-top:16px}}
"""

# --------------------------------------------------------------------------- C
# Evidence Ledger — warm-dark, amber + mono provenance, verification-as-dashboard (technical)
THEME_LEDGER = f"""
:root{{--bg:#16130d;--panel:#1e1a12;--fg:#e8e2d4;--muted:#9a9078;--line:#2c2618;--accent:#d8a24a;
--ok:#8bbf8b;--okbg:#1b2417;--warn:#d8a24a;--warnbg:#2a2210;--bad:#e08b6f;--badbg:#2c1a14;
--sans:{FONTS['sans']};--mono:{FONTS['mono']};}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--fg);font:16.5px/1.7 var(--sans);-webkit-font-smoothing:antialiased}}
.wrap{{max-width:880px;margin:0 auto;padding:64px 30px 140px}}
h1{{font:650 38px/1.15 var(--sans);letter-spacing:-0.02em;margin:0 0 10px;text-wrap:balance;color:#fbf7ec}}
.subtitle{{font:400 18px/1.5 var(--sans);color:var(--muted);margin:0 0 28px}}
h2{{font:600 12px/1.3 var(--mono);letter-spacing:0.2em;text-transform:uppercase;color:var(--accent);
margin:56px 0 18px;padding-bottom:9px;border-bottom:1px solid var(--line)}}
h2:before{{content:"// ";opacity:.5}}
h3{{font:600 20px/1.3 var(--sans);margin:28px 0 8px;letter-spacing:-0.01em;color:#fbf7ec}}
p{{text-wrap:pretty}}
.meta{{display:flex;flex-wrap:wrap;gap:12px;margin:22px 0 8px}}
.stat{{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:12px 16px;min-width:96px}}
.stat b{{font:600 24px/1 var(--mono);display:block;color:var(--accent)}}
.stat span{{font:500 10px/1.5 var(--mono);letter-spacing:0.12em;text-transform:uppercase;color:var(--muted)}}
.panel{{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:18px 20px;margin:14px 0}}
.chips{{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0}}
.pill{{font:600 12px/1 var(--mono);padding:5px 11px;border-radius:5px;border:1px solid var(--line);background:#00000030;color:var(--muted)}}
.pill.ok{{color:var(--ok);border-color:#31502f}}.pill.partial{{color:var(--warn);border-color:#4a3c16}}.pill.bad{{color:var(--bad);border-color:#4a2a1e}}
.claim{{margin:0}}
.body{{margin:10px 0 24px;line-height:1.8}}
.body .claim{{margin:0}}.body .claim.na{{color:var(--muted)}}
.sentence{{}}
.claim.partial .sentence{{background:var(--warnbg);box-shadow:inset 0 -2px 0 var(--warn)}}
.claim.bad .sentence{{background:var(--badbg);box-shadow:inset 0 -2px 0 var(--bad)}}
.cite{{font:600 0.74em/1 var(--mono);color:var(--accent);vertical-align:super;cursor:pointer;padding:0 2px}}
.cite:hover{{text-decoration:underline}}
.verdict{{font:600 10px/1 var(--mono);letter-spacing:0.06em;text-transform:uppercase;padding:2px 6px;margin-left:7px;border-radius:4px;cursor:help;white-space:nowrap}}
.verdict.ok{{color:var(--ok);background:var(--okbg)}}.verdict.partial{{color:var(--warn);background:var(--warnbg)}}.verdict.bad{{color:var(--bad);background:var(--badbg)}}
ol.timeline{{list-style:none;padding-left:2px;margin:8px 0}}
ol.timeline li{{border-left:1px solid var(--line);padding:0 0 16px 22px;position:relative;margin-left:4px}}
ol.timeline li:before{{content:"";position:absolute;left:-5px;top:8px;width:8px;height:8px;border-radius:1px;background:var(--accent)}}
.year{{font:600 14px/1 var(--mono);color:var(--accent);margin-right:10px}}
ul.tax,ul.tax ul{{list-style:none;padding-left:20px;margin:6px 0}}ul.tax>li{{margin:8px 0}}
.count{{color:var(--muted);font:500 13px/1 var(--mono)}}
.paper-chip{{display:inline-block;font:500 11.5px/1.4 var(--mono);background:#00000035;border:1px solid var(--line);border-radius:4px;padding:2px 8px;margin:3px 4px 0 0;color:var(--muted)}}
table{{border-collapse:collapse;width:100%;font:400 14px/1.5 var(--sans);display:block;overflow-x:auto;margin:6px 0}}
th{{font:600 10.5px/1.4 var(--mono);letter-spacing:0.1em;text-transform:uppercase;color:var(--muted);text-align:left;padding:9px 14px 9px 0;border-bottom:1px solid var(--accent)}}
td{{padding:9px 14px 9px 0;border-bottom:1px solid var(--line);vertical-align:top}}
td:first-child{{color:#fbf7ec}}
details{{border:1px solid var(--line);border-radius:8px;padding:12px 16px;margin:8px 0;background:var(--panel)}}
summary{{cursor:pointer;font:600 16px/1.4 var(--sans);color:#fbf7ec}}
.field{{margin:5px 0;font-size:15px}}.field b{{color:var(--accent);font:600 11px/1.5 var(--mono);letter-spacing:0.06em;text-transform:uppercase}}
.insuff{{color:var(--warn);font:400 13px/1.5 var(--mono);margin-top:8px}}
.prov{{color:var(--muted);font:400 12px/1.5 var(--mono)}}
.evkey{{font:600 12.5px/1 var(--mono);color:var(--accent)}}
#drawer{{position:fixed;top:0;right:0;height:100%;width:min(460px,92vw);background:#1a160e;border-left:1px solid var(--accent);
box-shadow:-16px 0 44px rgba(0,0,0,.5);transform:translateX(102%);transition:transform .24s ease;padding:28px;overflow-y:auto;z-index:50}}
#drawer.open{{transform:translateX(0)}}
#drawer h4{{font:600 15px/1.3 var(--mono);margin:0 0 4px;color:var(--accent)}}
#drawer .txt{{background:#00000040;border:1px solid var(--line);border-left:3px solid var(--accent);border-radius:4px;padding:14px 16px;margin:14px 0;font:400 15px/1.62 var(--sans);white-space:pre-wrap}}
#drawer .close{{float:right;cursor:pointer;border:none;background:none;font-size:24px;color:var(--muted);line-height:1}}
footer{{margin-top:50px;color:var(--muted);font:400 13px/1.6 var(--mono);border-top:1px solid var(--line);padding-top:16px}}
"""

THEMES = {"academic": THEME_ACADEMIC, "vellum": THEME_VELLUM, "ledger": THEME_LEDGER}


def main() -> None:
    report = SRC.read_text(encoding="utf-8")
    pre, _, rest = report.partition("<style>")
    _old_css, _, tail = rest.partition("</style>")  # tail = </head><body>...</html>
    for name, css in THEMES.items():
        html = f"{pre}<style>{css}</style>{tail}"
        (OUT / f"{name}.html").write_text(html, encoding="utf-8")
        print(f"wrote {name}.html ({len(html)} bytes)")


if __name__ == "__main__":
    main()
