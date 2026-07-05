"""Bake the approved demo's CSS into render/html.py's _CSS block, verbatim.

Guarantees the shipped report styling == the demo the user approved. Re-run
after editing a demo to re-bake.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTML_PY = ROOT / "src" / "harness" / "render" / "html.py"


def main(theme: str = "academic") -> None:
    demo = (Path(__file__).resolve().parent / f"{theme}.html").read_text(encoding="utf-8")
    css = demo.partition("<style>")[2].partition("</style>")[0].strip()

    src = HTML_PY.read_text(encoding="utf-8")
    pre, marker, rest = src.partition('_CSS = """')
    if not marker:
        raise SystemExit("could not find _CSS block in html.py")
    _old, _, post = rest.partition('"""')
    new = f'{pre}_CSS = """\n{css}\n"""{post}'
    HTML_PY.write_text(new, encoding="utf-8")
    print(f"baked '{theme}' CSS ({len(css)} chars) into {HTML_PY.relative_to(ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "academic")
