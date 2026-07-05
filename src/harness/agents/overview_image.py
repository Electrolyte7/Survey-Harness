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
import re
from pathlib import Path
from typing import Any

from ..config import Settings
from ..llm.gpt_image import GPTImageClient, GPTImageClientError
from ..schemas import Cards, OverviewImage, TaxonomyResult

MAX_NODES = 12
MAX_FINDINGS = 8
_OVERVIEW_DIR = "overview"
SECRET_RE = re.compile(r"sk-[A-Za-z0-9_\-]{8,}")


def generate_overview_image(
    topic: str,
    taxonomy: TaxonomyResult,
    cards: Cards,
    *,
    settings: Settings,
    output_dir: Path,
    force_mock: bool,
    logger: logging.Logger | None = None,
    client: Any | None = None,
) -> OverviewImage:
    log = logger or logging.getLogger("survey_harness")
    if not settings.enable_overview_image:
        return OverviewImage(
            topic=topic,
            source="disabled",
            reason="ENABLE_OVERVIEW_IMAGE is false.",
            model=settings.openai_image_model,
            size=settings.openai_image_size,
            quality=settings.openai_image_quality,
        )

    nodes = [r.name for r in taxonomy.roots if r.name][:MAX_NODES]
    findings = [c.core_idea for c in cards.cards if c.core_idea][:MAX_FINDINGS]
    caption = f"Overview of research on {topic}."
    prompt = (
        f"A single graphical-abstract figure summarizing an academic survey on '{topic}': "
        "arrange the main research categories and how representative directions relate."
    )
    out_dir = Path(output_dir) / _OVERVIEW_DIR
    prompt_path = _write_prompt(out_dir, prompt)
    rel_prompt = f"{_OVERVIEW_DIR}/{prompt_path.name}"

    if force_mock:
        path = _write_mock_svg(out_dir, topic, nodes)
        log.info("OverviewImage: wrote mock placeholder (%s).", path.name)
        return OverviewImage(
            topic=topic, image_path=f"{_OVERVIEW_DIR}/{path.name}", mime_type="image/svg+xml",
            source="mock", caption=caption + " (placeholder — not model-generated)", prompt=prompt,
            prompt_path=rel_prompt, model=settings.openai_image_model, size=settings.openai_image_size,
            quality=settings.openai_image_quality, inserted=True,
            metadata={"format": "svg", "mock": True, "safe_svg": True},
        )

    if not settings.openai_api_key and client is None:
        return OverviewImage(
            topic=topic,
            source="skipped",
            reason="OPENAI_API_KEY or OPENAI_IMAGE_API_KEY is not configured.",
            model=settings.openai_image_model,
            size=settings.openai_image_size,
            quality=settings.openai_image_quality,
            prompt=prompt,
            prompt_path=rel_prompt,
        )

    full_prompt = _overview_prompt(
        base_prompt=prompt,
        topic=topic,
        nodes=nodes,
        findings=findings,
        caption=caption,
    )
    prompt_path.write_text(full_prompt, encoding="utf-8")
    image_path = out_dir / "overview.png"
    style_reference = settings.openai_image_style_reference
    try:
        if client is None:
            client = GPTImageClient(
                api_key=settings.openai_api_key or "",
                model=settings.openai_image_model,
                timeout=settings.openai_image_timeout,
                base_url=settings.openai_image_api_base_url,
                response_format=settings.openai_image_response_format,
            )
        if hasattr(client, "generate"):
            client.generate(
                full_prompt,
                image_path,
                size=settings.openai_image_size,
                quality=settings.openai_image_quality,
                style_reference_path=style_reference,
            )
            result = {
                "ok": True,
                "artifact_path": str(image_path),
                "mime_type": "image/png",
                "bytes": image_path.stat().st_size if image_path.exists() else 0,
                "model": settings.openai_image_model,
            }
        else:
            # Backward-compatible test/adapter seam for callers that still pass
            # the older generate_research_figure tool client.
            result = client.generate_research_figure(
                {
                    "prompt": full_prompt,
                    "figure_type": "taxonomy",
                    "survey_topic": topic,
                    "taxonomy_nodes": nodes,
                    "key_findings": findings,
                    "caption": caption,
                    "size": settings.openai_image_size,
                    "filename": "overview.png",
                    "must_not_include": ["invented citations", "fake author names", "made-up benchmark numbers"],
                }
            )
            if result.get("ok"):
                src = Path(result["artifact_path"])
                if src.resolve() != image_path.resolve():
                    image_path.write_bytes(src.read_bytes())
    except Exception as exc:  # never break the pipeline on an image call
        safe_error = _safe_error_message(exc)
        log.warning("OverviewImage: generation errored, continuing without image: %s", safe_error)
        return OverviewImage(
            topic=topic, source="failed",
            reason="OpenAI image generation failed.",
            error=safe_error, prompt=full_prompt, prompt_path=rel_prompt,
            model=settings.openai_image_model, size=settings.openai_image_size,
            quality=settings.openai_image_quality,
            metadata={
                "error_type": exc.__class__.__name__,
                "client_metadata": _client_error_metadata(exc),
                "response_format": settings.openai_image_response_format,
            },
        )

    if not result.get("ok"):
        reason = result.get("message", result.get("error_type", "unknown error"))
        source = "skipped" if result.get("error_type") == "AuthError" else "failed"
        log.info("OverviewImage: %s (%s).", source, reason)
        return OverviewImage(
            topic=topic, source=source, reason=reason, prompt=full_prompt, prompt_path=rel_prompt,
            model=settings.openai_image_model, size=settings.openai_image_size,
            quality=settings.openai_image_quality,
        )

    # Normalize the artifact into <output_dir>/overview/overview.png (relative path in the report).
    src = Path(result["artifact_path"])
    dest = image_path
    if src.resolve() != dest.resolve():
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(src.read_bytes())
    log.info("OverviewImage: generated real image (%d bytes) via %s.", result.get("bytes", 0), result.get("model", ""))
    return OverviewImage(
        topic=topic, image_path=f"{_OVERVIEW_DIR}/overview.png", mime_type=result.get("mime_type", "image/png"),
        source=result.get("model", "gpt-image"), caption=caption, model=result.get("model", ""),
        prompt=full_prompt, prompt_path=rel_prompt, size=settings.openai_image_size,
        quality=settings.openai_image_quality, inserted=True,
        metadata={
            "format": "png",
            "response_format": settings.openai_image_response_format,
            "style_reference": str(style_reference) if style_reference else "",
        },
    )


def _write_prompt(out_dir: Path, prompt: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "overview_prompt.txt"
    path.write_text(prompt, encoding="utf-8")
    return path


def _overview_prompt(
    *,
    base_prompt: str,
    topic: str,
    nodes: list[str],
    findings: list[str],
    caption: str,
) -> str:
    node_text = "; ".join(nodes) if nodes else "core research categories"
    finding_text = "; ".join(findings) if findings else "representative methods and open challenges"
    return (
        "Create a publication-ready academic graphical abstract for a survey paper. "
        "Use a clean, vector-like research figure style with readable labels, aligned layout, "
        "neutral colors, and no decorative clutter. "
        "Do not invent citations, author names, benchmark numbers, DOI strings, or paper titles. "
        f"Topic: {topic}. "
        f"Base request: {base_prompt}. "
        f"Taxonomy nodes to include conceptually: {node_text}. "
        f"Key findings to represent conceptually: {finding_text}. "
        f"Caption intent: {caption}. "
        "Keep labels concise and generic when evidence is not precise."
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


def _safe_error_message(exc: Exception) -> str:
    message = str(exc) or exc.__class__.__name__
    return SECRET_RE.sub("sk-***", message)


def _client_error_metadata(exc: Exception) -> dict[str, Any]:
    if isinstance(exc, GPTImageClientError):
        return _sanitize_metadata(exc.metadata)
    return {}


def _sanitize_metadata(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _sanitize_metadata(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize_metadata(item) for item in value]
    if isinstance(value, str):
        return SECRET_RE.sub("sk-***", value)
    return value
