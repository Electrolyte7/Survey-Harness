"""Optional stage: a survey-level overview figure (graphical abstract).

Wires the merged ``generate_research_figure`` skill into the pipeline so image
generation is actually used: it turns the taxonomy + card core-ideas into a
publication-style overview image via an OpenAI-compatible endpoint.

Non-blocking by design — it never raises and never breaks a run:
- ``force_mock`` (offline / --mock) -> a self-contained SVG placeholder so the
  report visibly shows the overview slot with no API call.
- no API key -> ``skipped`` (no image), pipeline continues.
- API/parse error -> ``failed`` (no image), pipeline continues.
- success -> a real PNG saved under ``<output_dir>/overview/``.
"""
from __future__ import annotations

import html
import logging
from pathlib import Path

from ..config import Settings
from ..schemas import Cards, OverviewImage, TaxonomyResult
from ..skills.adapters.image_generation import ResearchImageClient

MAX_NODES = 12
MAX_FINDINGS = 8
_OVERVIEW_DIR = "overview"


def generate_overview_image(
    topic: str,
    taxonomy: TaxonomyResult,
    cards: Cards,
    *,
    settings: Settings,
    output_dir: Path,
    force_mock: bool,
    logger: logging.Logger | None = None,
    client: ResearchImageClient | None = None,
) -> OverviewImage:
    log = logger or logging.getLogger("survey_harness")
    if not settings.enable_overview_image:
        return OverviewImage(topic=topic, source="disabled", reason="ENABLE_OVERVIEW_IMAGE is false.")

    nodes = [r.name for r in taxonomy.roots if r.name][:MAX_NODES]
    findings = [c.core_idea for c in cards.cards if c.core_idea][:MAX_FINDINGS]
    caption = f"Overview of research on {topic}."
    prompt = (
        f"A single graphical-abstract figure summarizing an academic survey on '{topic}': "
        "arrange the main research categories and how representative directions relate."
    )
    out_dir = Path(output_dir) / _OVERVIEW_DIR

    if force_mock:
        path = _write_mock_svg(out_dir, topic, nodes)
        log.info("OverviewImage: wrote mock placeholder (%s).", path.name)
        return OverviewImage(
            topic=topic, image_path=f"{_OVERVIEW_DIR}/{path.name}", mime_type="image/svg+xml",
            source="mock", caption=caption + " (placeholder — not model-generated)", prompt=prompt,
        )

    client = client or ResearchImageClient(
        api_base_url=settings.openai_image_api_base_url,
        api_key=settings.openai_api_key,
        response_model=settings.openai_image_response_model,
        image_model=settings.openai_image_model,
        output_dir=out_dir,
        timeout=settings.openai_image_timeout,
    )
    args = {
        "prompt": prompt,
        "figure_type": "taxonomy",
        "survey_topic": topic,
        "taxonomy_nodes": nodes,
        "key_findings": findings,
        "caption": caption,
        "size": settings.openai_image_size,
        "filename": "overview.png",
        "must_not_include": ["invented citations", "fake author names", "made-up benchmark numbers"],
    }
    try:
        result = client.generate_research_figure(args)
    except Exception as exc:  # never break the pipeline on an image call
        log.warning("OverviewImage: generation errored, continuing without image: %s", exc)
        return OverviewImage(topic=topic, source="failed", reason=str(exc), prompt=prompt)

    if not result.get("ok"):
        reason = result.get("message", result.get("error_type", "unknown error"))
        source = "skipped" if result.get("error_type") == "AuthError" else "failed"
        log.info("OverviewImage: %s (%s).", source, reason)
        return OverviewImage(topic=topic, source=source, reason=reason, prompt=prompt)

    # Normalize the artifact into <output_dir>/overview/overview.png (relative path in the report).
    src = Path(result["artifact_path"])
    dest = out_dir / "overview.png"
    if src.resolve() != dest.resolve():
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(src.read_bytes())
    log.info("OverviewImage: generated real image (%d bytes) via %s.", result.get("bytes", 0), result.get("model", ""))
    return OverviewImage(
        topic=topic, image_path=f"{_OVERVIEW_DIR}/overview.png", mime_type=result.get("mime_type", "image/png"),
        source=result.get("model", "gpt-image"), caption=caption, model=result.get("model", ""), prompt=prompt,
    )


def _write_mock_svg(out_dir: Path, topic: str, nodes: list[str]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = "".join(
        f"<text x='60' y='{150 + i * 46}' font-family='Georgia, serif' font-size='22' fill='#1f5fa8'>"
        f"&#8226; {html.escape(n[:52])}</text>"
        for i, n in enumerate(nodes[:8])
    )
    svg = (
        "<svg xmlns='http://www.w3.org/2000/svg' width='1024' height='576' viewBox='0 0 1024 576'>"
        "<rect width='1024' height='576' fill='#fcfbf8'/>"
        "<rect x='24' y='24' width='976' height='528' fill='none' stroke='#e6e0d3' stroke-width='2'/>"
        "<text x='60' y='86' font-family='Iowan Old Style, Palatino, Georgia, serif' font-size='34' "
        "font-weight='600' fill='#1b1a17'>" + html.escape(topic[:60]) + "</text>"
        "<text x='60' y='118' font-family='Avenir Next, Helvetica, sans-serif' font-size='15' "
        "letter-spacing='2' fill='#6f6a60'>SURVEY OVERVIEW &#183; PLACEHOLDER</text>"
        + rows +
        "<text x='60' y='548' font-family='Avenir Next, Helvetica, sans-serif' font-size='13' fill='#9a6a1c'>"
        "Set OPENAI_API_KEY to generate a real overview figure.</text>"
        "</svg>"
    )
    path = out_dir / "overview.svg"
    path.write_text(svg, encoding="utf-8")
    return path
