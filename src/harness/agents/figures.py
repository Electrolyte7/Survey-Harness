from __future__ import annotations

import base64
import binascii
import html
import logging
import re
import shutil
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from ..schemas import Cards, Discovery, FigureCollection, FigureItem, PaperRef, TaxonomyResult
from ..skills.adapters.mineru import MinerUClient
from ..skills.adapters.sciverse import SciverseClient
from ..utils.io import ensure_dir

FIGURE_MAX_PAPERS = 6
MAX_LIVE_FIGURE_CANDIDATES = 24
MAX_SELECTED_FIGURES = 3
SCIVERSE_CONTENT_LIMIT = 60_000
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".svg"}
DATA_URI_RE = re.compile(r"^data:image/(?P<kind>png|jpe?g|webp|svg\+xml);base64,(?P<data>.+)$", re.I | re.S)
MARKDOWN_IMAGE_RE = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<src>[^)\s]+)(?:\s+\"[^\"]*\")?\)")
HTML_IMAGE_RE = re.compile(
    r"<img\b[^>]*\bsrc\s*=\s*(?P<quote>['\"]?)(?P<src>[^'\"\s>]+)(?P=quote)[^>]*>",
    re.IGNORECASE,
)


class FigureAgent:
    def __init__(
        self,
        output_dir: Path,
        *,
        force_mock: bool = False,
        logger: logging.Logger | None = None,
        mineru_client: MinerUClient | None = None,
        sciverse_client: SciverseClient | None = None,
        session: Any | None = None,
        max_papers: int = FIGURE_MAX_PAPERS,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.figures_dir = self.output_dir / "figures"
        self.force_mock = force_mock
        self.logger = logger or logging.getLogger("survey_harness")
        self.mineru_client = mineru_client
        self.sciverse_client = sciverse_client
        self.session = session or requests.Session()
        self.max_papers = max(0, max_papers)

    def extract_and_select(
        self,
        topic: str,
        discovery: Discovery,
        cards: Cards | None = None,
        taxonomy: TaxonomyResult | None = None,
    ) -> FigureCollection:
        del cards, taxonomy
        try:
            figures = self._mock_figures(topic, discovery) if self.force_mock else self._live_figures(discovery)
        except Exception as exc:  # pragma: no cover - pipeline boundary guard
            self.logger.warning("Figure extraction failed; continuing without figures: %s", exc)
            figures = []
        return FigureCollection(topic=topic, figures=self._select(figures))

    def _mock_figures(self, topic: str, discovery: Discovery) -> list[FigureItem]:
        ensure_dir(self.figures_dir)
        paper_ids = [paper.paper_id for paper in discovery.papers] or ["mock-paper"]
        specs = [
            ("figure_001.svg", "taxonomy", "Mock taxonomy overview figure"),
            ("figure_002.svg", "pipeline", "Mock method pipeline figure"),
            ("figure_003.svg", "comparison", "Mock comparison figure"),
        ]
        figures: list[FigureItem] = []
        for index, (filename, figure_type, caption) in enumerate(specs, start=1):
            path = self.figures_dir / filename
            path.write_text(_mock_svg(topic, caption), encoding="utf-8")
            figures.append(
                FigureItem(
                    figure_id=f"figure_{index:03d}",
                    paper_id=paper_ids[(index - 1) % len(paper_ids)],
                    image_path=f"figures/{filename}",
                    caption=f"{caption} for {topic}; generated in mock mode.",
                    source="mock",
                    figure_type=figure_type,
                    selected=True,
                    selected_for_section="Selected Source Figures",
                    relevance_score=1.0,
                    reason="mock figure for offline demo",
                    metadata={"mock": True, "safe_svg": True},
                )
            )
        return figures

    def _live_figures(self, discovery: Discovery) -> list[FigureItem]:
        ensure_dir(self.figures_dir)
        figures: list[FigureItem] = []
        counter = 1
        # TODO: If PaperRef grows metadata, also inspect stored MinerU task ids/results there.
        for paper in discovery.papers[: self.max_papers]:
            try:
                extracted, counter = self._figures_for_paper(paper, counter)
                figures.extend(extracted)
            except Exception as exc:
                self.logger.warning("Figure extraction failed for %s; continuing: %s", paper.paper_id, exc)
            if len(figures) >= MAX_LIVE_FIGURE_CANDIDATES:
                return figures[:MAX_LIVE_FIGURE_CANDIDATES]
        return figures

    def _figures_for_paper(self, paper: PaperRef, counter: int) -> tuple[list[FigureItem], int]:
        if paper.source == "arxiv" and paper.arxiv_id:
            return self._arxiv_figures(paper, counter)
        if paper.source == "sciverse" and paper.doc_id:
            return self._sciverse_figures(paper, counter)
        return [], counter

    def _arxiv_figures(self, paper: PaperRef, counter: int) -> tuple[list[FigureItem], int]:
        pdf_url = f"https://arxiv.org/pdf/{paper.arxiv_id}"
        try:
            result = self._mineru().parse_url({"url": pdf_url, "poll": True, "page_range": "1-20"})
        except Exception as exc:
            self.logger.warning("MinerU parse_url failed for %s: %s", paper.paper_id, exc)
            return [], counter
        if not result.get("ok", True):
            self.logger.warning("MinerU parse_url failed for %s: %s", paper.paper_id, result.get("message"))
            return [], counter
        candidates = _extract_candidate_figures(result)
        return self._save_candidates(paper, candidates, counter, source="mineru")

    def _sciverse_figures(self, paper: PaperRef, counter: int) -> tuple[list[FigureItem], int]:
        try:
            result = self._sciverse().read_content(
                {"doc_id": paper.doc_id, "offset": 0, "limit": SCIVERSE_CONTENT_LIMIT}
            )
        except Exception as exc:
            self.logger.warning("Sciverse read_content failed for %s: %s", paper.paper_id, exc)
            return [], counter
        if not result.get("ok", True):
            self.logger.warning("Sciverse read_content failed for %s: %s", paper.paper_id, result.get("message"))
            return [], counter
        markdown = _text_from_sciverse_content(result)
        candidates = _figures_from_markdown(markdown, paper_title=paper.title)
        saved: list[FigureItem] = []
        for candidate in candidates:
            src = str(candidate.get("image") or "").strip()
            if _is_http_url(src):
                candidate = {**candidate, "image": src}
            elif _is_sciverse_resource_name(src):
                resource = self._download_sciverse_resource(src)
                if resource is None:
                    continue
                image_bytes, ext = resource
                candidate = {**candidate, "image": {"bytes": image_bytes, "type": ext}}
            else:
                continue
            extracted, counter = self._save_candidates(paper, [candidate], counter, source="sciverse")
            saved.extend(extracted)
            if len(saved) >= MAX_LIVE_FIGURE_CANDIDATES:
                break
        return saved, counter

    def _save_candidates(
        self,
        paper: PaperRef,
        candidates: list[dict[str, Any]],
        counter: int,
        *,
        source: str,
    ) -> tuple[list[FigureItem], int]:
        figures: list[FigureItem] = []
        for candidate in candidates:
            if len(figures) >= MAX_LIVE_FIGURE_CANDIDATES:
                break
            image_path = self._save_live_image(candidate.get("image"), counter)
            if not image_path:
                continue
            caption = _clean_text(candidate.get("caption")) or f"Figure from {paper.title}"
            figures.append(
                FigureItem(
                    figure_id=f"figure_{counter:03d}",
                    paper_id=paper.paper_id,
                    image_path=image_path,
                    caption=caption,
                    page=_as_int(candidate.get("page")),
                    section=_clean_text(candidate.get("section")) or None,
                    source=source,
                    figure_type=_infer_figure_type(_candidate_text(candidate)),
                    metadata={
                        "label": _clean_text(candidate.get("label")),
                        "text": _clean_text(candidate.get("text")),
                    },
                )
            )
            counter += 1
        return figures, counter

    def _save_live_image(self, value: Any, counter: int) -> str | None:
        image_bytes: bytes | None = None
        ext: str | None = None
        source_path: Path | None = None
        if isinstance(value, dict):
            ext = _extension_from_value(value.get("format") or value.get("extension") or value.get("type"))
            value = value.get("bytes") or value.get("data") or value.get("base64") or value.get("path") or value.get("url")
        if isinstance(value, bytes):
            image_bytes = value
            ext = ext or _infer_extension_from_bytes(image_bytes)
        elif isinstance(value, str):
            text = value.strip()
            data_match = DATA_URI_RE.match(text)
            if data_match:
                ext = _extension_from_value(data_match.group("kind"))
                try:
                    image_bytes = base64.b64decode(data_match.group("data"), validate=True)
                except binascii.Error as exc:
                    self.logger.warning("Skipping invalid base64 image data: %s", exc)
                    return None
            elif _looks_like_base64_image(text):
                try:
                    image_bytes = base64.b64decode(text, validate=True)
                    ext = ext or _infer_extension_from_bytes(image_bytes)
                except binascii.Error:
                    return None
            elif _is_http_url(text):
                downloaded = self._download_image(text)
                if downloaded is None:
                    return None
                image_bytes, ext = downloaded
            else:
                path = Path(text).expanduser()
                if not path.is_absolute():
                    path = Path.cwd() / path
                if not path.exists() or not path.is_file():
                    return None
                source_path = path.resolve()
                ext = ext or source_path.suffix.casefold()
        ext = _normalize_extension(ext)
        if ext is None:
            self.logger.info("Skipping image with unsupported or unknown extension.")
            return None
        target = self.figures_dir / f"figure_{counter:03d}{ext}"
        if source_path is not None:
            shutil.copyfile(source_path, target)
        elif image_bytes is not None:
            target.write_bytes(image_bytes)
        else:
            return None
        return f"figures/{target.name}"

    def _download_image(self, url: str) -> tuple[bytes, str | None] | None:
        try:
            response = self.session.get(url, timeout=20)
        except Exception as exc:
            self.logger.warning("Image download failed: %s", exc)
            return None
        if response.status_code >= 400:
            self.logger.warning("Image download failed with HTTP %s: %s", response.status_code, url)
            return None
        ext = _extension_from_value(response.headers.get("content-type")) or _extension_from_value(urlparse(url).path)
        return response.content, ext

    def _download_sciverse_resource(self, resource_name: str) -> tuple[bytes, str] | None:
        try:
            result = self._sciverse().get_resource({"file_name": resource_name})
        except Exception as exc:
            self.logger.warning("Sciverse get_resource failed for %s: %s", resource_name, exc)
            return None
        if not result.get("ok", True):
            self.logger.warning("Sciverse get_resource failed for %s: %s", resource_name, result.get("message"))
            return None
        image_bytes = result.get("bytes")
        if not isinstance(image_bytes, bytes) or not image_bytes:
            return None
        ext = _normalize_extension(
            _extension_from_value(result.get("mime_type")) or _extension_from_value(resource_name)
        )
        if ext is None:
            return None
        return image_bytes, ext

    def _mineru(self) -> MinerUClient:
        if self.mineru_client is None:
            self.mineru_client = MinerUClient()
        return self.mineru_client

    def _sciverse(self) -> SciverseClient:
        if self.sciverse_client is None:
            self.sciverse_client = SciverseClient()
        return self.sciverse_client

    def _select(self, figures: list[FigureItem]) -> list[FigureItem]:
        selected = 0
        out: list[FigureItem] = []
        for figure in figures:
            choose = selected < MAX_SELECTED_FIGURES and bool(figure.image_path)
            if choose:
                selected += 1
            out.append(
                figure.model_copy(
                    update={
                        "selected": choose,
                        "selected_for_section": "Selected Source Figures" if choose else figure.selected_for_section,
                        "relevance_score": figure.relevance_score or (1.0 if choose else 0.0),
                        "reason": figure.reason or ("selected by first-use ranking" if choose else ""),
                    }
                )
            )
        return out


def _extract_candidate_figures(raw: Any) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    _collect_candidates(raw, candidates)
    for markdown in _string_values(_metadata_values(raw, {"markdown", "md", "content", "text"})):
        candidates.extend(_figures_from_markdown(markdown))
    return candidates


def _collect_candidates(raw: Any, candidates: list[dict[str, Any]]) -> None:
    if isinstance(raw, dict):
        image_value = _image_value(raw)
        if image_value is not None:
            candidates.append(
                {
                    "image": image_value,
                    "caption": _first_field(raw, {"caption", "figure_caption", "caption_text", "title", "alt"}),
                    "page": _first_field(raw, {"page", "page_no", "page_number"}),
                    "section": _first_field(raw, {"section", "section_title", "heading", "header"}),
                    "label": _first_field(raw, {"label", "figure_label", "name"}),
                    "text": _first_field(raw, {"text", "ocr", "ocr_text", "surrounding_text", "context", "content"}),
                }
            )
        for value in raw.values():
            _collect_candidates(value, candidates)
    elif isinstance(raw, list):
        for item in raw:
            _collect_candidates(item, candidates)


def _figures_from_markdown(markdown: str, *, paper_title: str = "") -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for match in MARKDOWN_IMAGE_RE.finditer(markdown or ""):
        before = markdown[max(0, match.start() - 700) : match.start()]
        after = markdown[match.end() : match.end() + 700]
        candidates.append(
            {
                "image": match.group("src"),
                "caption": match.group("alt").strip() or _caption_from_context(before, after, paper_title),
                "section": _section_from_context(before),
                "label": _figure_label_from_context(before, after),
                "text": _clean_markdown_context(f"{before} {after}"),
            }
        )
    for match in HTML_IMAGE_RE.finditer(markdown or ""):
        before = markdown[max(0, match.start() - 700) : match.start()]
        after = markdown[match.end() : match.end() + 700]
        candidates.append(
            {
                "image": match.group("src"),
                "caption": _caption_from_context(before, after, paper_title),
                "section": _section_from_context(before),
                "label": _figure_label_from_context(before, after),
                "text": _clean_markdown_context(f"{before} {after}"),
            }
        )
    return candidates


def _image_value(raw: dict[str, Any]) -> Any:
    for key in ("image", "image_data", "img", "bytes", "data", "base64", "path", "url", "src"):
        value = raw.get(key)
        if value:
            return value
    return None


def _metadata_values(raw: Any, keys: set[str]) -> list[Any]:
    found: list[Any] = []
    if isinstance(raw, dict):
        for key, value in raw.items():
            if str(key).lower() in keys:
                found.append(value)
            found.extend(_metadata_values(value, keys))
    elif isinstance(raw, list):
        for item in raw:
            found.extend(_metadata_values(item, keys))
    return found


def _string_values(values: list[Any]) -> list[str]:
    return [value for value in values if isinstance(value, str) and value.strip()]


def _first_field(raw: dict[str, Any], keys: set[str]) -> Any:
    for key in keys:
        value = raw.get(key)
        if value:
            return value
    return ""


def _text_from_sciverse_content(result: dict[str, Any]) -> str:
    for key in ("text", "markdown", "content"):
        value = result.get(key)
        if isinstance(value, str):
            return value
    data = result.get("data")
    if isinstance(data, dict):
        return _text_from_sciverse_content(data)
    return ""


def _caption_from_context(before: str, after: str, paper_title: str) -> str:
    context = _clean_markdown_context(f"{before} {after}")
    match = re.search(r"\b(?:Fig\.?|Figure)\s*\d+[a-z]?\s*[:.\-]?\s*[^.?!\n]{8,220}[.?!]?", context, re.I)
    if match:
        return _clean_text(match.group(0))
    section = _section_from_context(before)
    if section:
        return f"{section} figure from {paper_title}" if paper_title else f"{section} figure"
    return f"Figure from {paper_title}" if paper_title else "Extracted paper figure"


def _section_from_context(before: str) -> str:
    headings = re.findall(r"^#{1,6}\s+(.+?)\s*$", before or "", flags=re.MULTILINE)
    return _clean_markdown_context(headings[-1])[:120] if headings else ""


def _figure_label_from_context(before: str, after: str) -> str:
    context = _clean_markdown_context(f"{before} {after}")
    match = re.search(r"\b(?:Fig\.?|Figure)\s*\d+[a-z]?", context, flags=re.IGNORECASE)
    return match.group(0) if match else ""


def _clean_markdown_context(value: str) -> str:
    value = MARKDOWN_IMAGE_RE.sub(" ", value or "")
    value = HTML_IMAGE_RE.sub(" ", value)
    value = re.sub(r"<[^>]+>", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def _candidate_text(candidate: dict[str, Any]) -> str:
    return " ".join(_clean_text(candidate.get(key)) for key in ("caption", "section", "label", "text"))


def _infer_figure_type(text: str) -> str:
    lower = text.lower()
    if any(term in lower for term in ("taxonomy", "overview", "framework")):
        return "framework"
    if any(term in lower for term in ("pipeline", "workflow", "process")):
        return "pipeline"
    if any(term in lower for term in ("result", "performance", "benchmark")):
        return "results"
    return "unknown"


def _clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _as_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _extension_from_value(value: Any) -> str | None:
    text = str(value or "").strip().lower()
    if not text:
        return None
    if "png" in text:
        return ".png"
    if "jpeg" in text or "jpg" in text:
        return ".jpg"
    if "webp" in text:
        return ".webp"
    if "svg" in text:
        return ".svg"
    suffix = Path(urlparse(text).path).suffix.lower()
    return suffix if suffix else None


def _normalize_extension(ext: str | None) -> str | None:
    if not ext:
        return None
    ext = ext.lower()
    if not ext.startswith("."):
        ext = "." + ext
    return ext if ext in IMAGE_EXTENSIONS else None


def _infer_extension_from_bytes(value: bytes) -> str | None:
    if value.startswith(b"\x89PNG"):
        return ".png"
    if value.startswith(b"\xff\xd8"):
        return ".jpg"
    if value.startswith(b"RIFF") and b"WEBP" in value[:16]:
        return ".webp"
    if value.lstrip().startswith(b"<svg"):
        return ".svg"
    return None


def _looks_like_base64_image(text: str) -> bool:
    return len(text) > 40 and re.fullmatch(r"[A-Za-z0-9+/=\s]+", text) is not None


def _is_http_url(value: str) -> bool:
    return value.startswith(("http://", "https://"))


def _is_sciverse_resource_name(value: str) -> bool:
    if not value or _is_http_url(value) or value.startswith(("data:", "/")):
        return False
    return Path(urlparse(value).path).suffix.lower() in IMAGE_EXTENSIONS


def _mock_svg(topic: str, caption: str) -> str:
    safe_topic = html.escape(topic[:80])
    safe_caption = html.escape(caption[:120])
    return (
        "<svg xmlns='http://www.w3.org/2000/svg' width='900' height='480' viewBox='0 0 900 480'>"
        "<rect width='900' height='480' fill='#fcfbf8'/>"
        "<rect x='40' y='40' width='820' height='400' rx='10' fill='#eef6f5' stroke='#d8e8e5'/>"
        f"<text x='450' y='135' text-anchor='middle' font-family='Arial, sans-serif' font-size='30' font-weight='700' fill='#1f2933'>{safe_topic}</text>"
        f"<text x='450' y='180' text-anchor='middle' font-family='Arial, sans-serif' font-size='18' fill='#51606d'>{safe_caption}</text>"
        "<circle cx='260' cy='300' r='48' fill='#d8ecff' stroke='#1f5fa8'/>"
        "<circle cx='450' cy='300' r='48' fill='#dff4e8' stroke='#2f7d55'/>"
        "<circle cx='640' cy='300' r='48' fill='#f6ead4' stroke='#9a6a1c'/>"
        "<path d='M310 300h88M500 300h88' stroke='#6f6a60' stroke-width='4' fill='none'/>"
        "</svg>"
    )
