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

from ..schemas import Cards, Discovery, Evidence, FigureCollection, FigureItem, PaperRef, TaxonomyResult
from ..skills.adapters.mineru import MinerUClient
from ..skills.adapters.sciverse import SciverseClient
from ..utils.io import ensure_dir

TARGET_SECTIONS = [
    "Taxonomy",
    "Representative Methods",
    "Method Comparison",
    "Challenges and Future Directions",
]
HIGH_VALUE_TERMS = {
    "architecture",
    "benchmark",
    "comparison",
    "evaluation",
    "framework",
    "method",
    "model",
    "overview",
    "performance",
    "pipeline",
    "result",
    "results",
    "taxonomy",
}
FIGURE_TYPE_TERMS = {
    "framework": {"framework", "overview", "taxonomy"},
    "architecture": {"architecture", "model", "module", "network"},
    "pipeline": {"pipeline", "workflow", "process"},
    "results": {"result", "results", "performance", "accuracy", "score"},
    "table": {"table"},
    "qualitative": {"qualitative", "example", "visualization"},
}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
FIGURE_IMAGE_EXTENSIONS = IMAGE_EXTENSIONS | {".svg"}
DATA_URI_RE = re.compile(r"^data:image/(?P<kind>png|jpe?g|webp|svg\+xml);base64,(?P<data>.+)$", re.I | re.S)
MARKDOWN_IMAGE_RE = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<src>[^)\s]+)(?:\s+\"[^\"]*\")?\)")
HTML_IMAGE_RE = re.compile(
    r"<img\b[^>]*\bsrc\s*=\s*(?P<quote>['\"]?)(?P<src>[^'\"\s>]+)(?P=quote)[^>]*>",
    re.IGNORECASE,
)
SCIVERSE_CONTENT_LIMIT = 60_000
MAX_LIVE_PAPERS = 8
MAX_IMAGES_PER_PAPER = 4
MAX_FIGURE_CANDIDATES = 24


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
    ) -> None:
        self.output_dir = Path(output_dir)
        self.figures_dir = self.output_dir / "figures"
        self.force_mock = force_mock
        self.logger = logger or logging.getLogger(__name__)
        self.mineru_client = mineru_client
        self.sciverse_client = sciverse_client
        self.session = session or requests.Session()

    def extract_and_select(
        self,
        topic: str,
        discovery: Discovery,
        evidences: list[Evidence],
        taxonomy: TaxonomyResult | None = None,
        cards: Cards | None = None,
    ) -> FigureCollection:
        try:
            figures = (
                self._mock_figures(topic, discovery)
                if self.force_mock
                else self._live_figures(discovery, taxonomy=taxonomy)
            )
        except Exception as exc:  # pragma: no cover - pipeline boundary guard
            self.logger.warning("Figure extraction failed; continuing without figures: %s", exc)
            figures = []
        return self.select_figures(topic, discovery, evidences, taxonomy, cards, figures)

    def select_figures(
        self,
        topic: str,
        discovery: Discovery,
        evidences: list[Evidence],
        taxonomy: TaxonomyResult | None,
        cards: Cards | None,
        figures: FigureCollection | list[FigureItem],
    ) -> FigureCollection:
        raw_figures = figures.figures if isinstance(figures, FigureCollection) else figures
        deduped: list[FigureItem] = []
        seen: set[str] = set()
        for figure in raw_figures:
            key = _dedupe_key(figure)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(figure)

        scored = [
            self._score_figure(topic, discovery, evidences, taxonomy, cards, figure)
            for figure in deduped
        ]
        selected_ids: set[str] = set()
        used_sections: set[str] = set()
        for figure in sorted(scored, key=lambda item: item.relevance_score, reverse=True):
            if len(selected_ids) >= 3:
                break
            target = figure.selected_for_section or "Representative Methods"
            if target in used_sections or not figure.caption.strip():
                continue
            if figure.relevance_score < 1.0 and figure.source != "mock":
                continue
            selected_ids.add(figure.figure_id)
            used_sections.add(target)

        final_figures = [
            figure.model_copy(update={"selected": figure.figure_id in selected_ids})
            for figure in scored
        ]
        return FigureCollection(topic=topic, figures=final_figures)

    def clear_figures_dir(self) -> None:
        ensure_dir(self.figures_dir)
        for path in self.figures_dir.iterdir():
            if path.is_file() and path.suffix.casefold() in FIGURE_IMAGE_EXTENSIONS:
                path.unlink()

    def _mock_figures(self, topic: str, discovery: Discovery) -> list[FigureItem]:
        ensure_dir(self.figures_dir)
        paper_ids = [paper.paper_id for paper in discovery.papers] or ["mock-paper"]
        templates = [
            ("mock_figure_001.svg", "taxonomy", "Taxonomy", f"Demo taxonomy overview figure for {topic}."),
            ("mock_figure_002.svg", "pipeline", "Representative Methods", f"Demo method pipeline figure for {topic}."),
            ("mock_figure_003.svg", "results", "Method Comparison", f"Demo evaluation comparison figure for {topic}."),
        ]
        figures: list[FigureItem] = []
        for index, (filename, figure_type, section, caption) in enumerate(templates, start=1):
            path = self.figures_dir / filename
            path.write_text(_mock_svg(topic, section, figure_type), encoding="utf-8")
            figures.append(
                FigureItem(
                    figure_id=f"figure_{index:03d}",
                    paper_id=paper_ids[(index - 1) % len(paper_ids)],
                    image_path=f"figures/{filename}",
                    caption=caption,
                    section=section,
                    source="mock",
                    figure_type=figure_type,
                    metadata={"mock": True, "safe_svg": True},
                )
            )
        return figures

    def _live_figures(
        self,
        discovery: Discovery,
        *,
        taxonomy: TaxonomyResult | None,
    ) -> list[FigureItem]:
        figures: list[FigureItem] = []
        counter = 1
        for paper in _ordered_papers_for_figures(discovery, taxonomy)[:MAX_LIVE_PAPERS]:
            extracted, counter = self._sciverse_figures_for_paper(paper, counter)
            figures.extend(extracted)
            if len(figures) >= MAX_FIGURE_CANDIDATES:
                break
            extracted, counter = self._mineru_figures_for_paper(paper, counter)
            figures.extend(extracted)
            if len(figures) >= MAX_FIGURE_CANDIDATES:
                break
        return figures[:MAX_FIGURE_CANDIDATES]

    def _sciverse_figures_for_paper(self, paper: PaperRef, counter_start: int) -> tuple[list[FigureItem], int]:
        doc_id = paper.doc_id
        if not doc_id:
            return [], counter_start
        try:
            result = self._sciverse().read_content(
                {"doc_id": doc_id, "offset": 0, "limit": SCIVERSE_CONTENT_LIMIT}
            )
        except Exception as exc:
            self.logger.warning("Sciverse read_content failed for %s: %s", paper.paper_id, exc)
            return [], counter_start
        if not result.get("ok", True):
            return [], counter_start

        markdown = _text_from_sciverse_content(result)
        candidates = _rank_markdown_candidates(_figures_from_markdown(markdown, paper_title=paper.title))
        figures: list[FigureItem] = []
        counter = counter_start
        for candidate in candidates[:MAX_IMAGES_PER_PAPER]:
            resource_name = _clean_text(candidate.get("image"))
            if not _is_sciverse_resource_name(resource_name):
                continue
            resource = self._download_sciverse_resource(resource_name)
            if resource is None:
                continue
            image_bytes, ext = resource
            saved_path = self._save_live_image({"bytes": image_bytes, "type": ext}, counter)
            if not saved_path:
                continue
            figure_id = f"figure_{counter:03d}"
            figure_text = _candidate_text(candidate)
            figures.append(
                FigureItem(
                    figure_id=figure_id,
                    paper_id=paper.paper_id,
                    image_path=saved_path,
                    caption=_clean_text(candidate.get("caption")) or f"Figure from {paper.title}",
                    section=_clean_text(candidate.get("section")) or None,
                    source="sciverse",
                    figure_type=_infer_figure_type(figure_text),
                    metadata={
                        "doc_id": doc_id,
                        "resource_name": resource_name,
                        "label": _clean_text(candidate.get("label")),
                        "text": _clean_text(candidate.get("text")),
                    },
                )
            )
            counter += 1
        return figures, counter

    def _mineru_figures_for_paper(self, paper: PaperRef, counter_start: int) -> tuple[list[FigureItem], int]:
        if not paper.arxiv_id:
            return [], counter_start
        pdf_url = f"https://arxiv.org/pdf/{paper.arxiv_id}"
        try:
            result = self._mineru().parse_url({"url": pdf_url, "poll": True, "page_range": "1-20"})
        except Exception as exc:
            self.logger.warning("MinerU figure parse failed for %s: %s", paper.paper_id, exc)
            return [], counter_start
        if not result.get("ok", True):
            return [], counter_start
        return self._figures_from_mineru_result(paper, result, counter_start)

    def _figures_from_mineru_result(
        self,
        paper: PaperRef,
        result: dict[str, Any],
        counter_start: int,
    ) -> tuple[list[FigureItem], int]:
        candidates = _extract_candidate_figures(result)
        figures: list[FigureItem] = []
        counter = counter_start
        for candidate in candidates:
            saved_path = self._save_live_image(candidate.get("image"), counter)
            if not saved_path:
                continue
            figure_text = _candidate_text(candidate)
            figures.append(
                FigureItem(
                    figure_id=f"figure_{counter:03d}",
                    paper_id=paper.paper_id,
                    image_path=saved_path,
                    caption=_clean_text(candidate.get("caption")),
                    page=_as_int(candidate.get("page")),
                    section=_clean_text(candidate.get("section")) or None,
                    source="mineru",
                    figure_type=_infer_figure_type(figure_text),
                    metadata={"label": _clean_text(candidate.get("label")), "text": _clean_text(candidate.get("text"))},
                )
            )
            counter += 1
        return figures, counter

    def _download_sciverse_resource(self, resource_name: str) -> tuple[bytes, str] | None:
        try:
            result = self._sciverse().get_resource({"file_name": resource_name})
        except Exception as exc:
            self.logger.warning("Sciverse get_resource failed for %s: %s", resource_name, exc)
            return None
        if not result.get("ok", True):
            return None
        image_bytes = result.get("bytes")
        if not isinstance(image_bytes, bytes) or not image_bytes:
            return None
        ext = _normalize_live_extension(
            _extension_from_value(result.get("mime_type")) or _extension_from_value(resource_name)
        )
        if ext is None:
            return None
        return image_bytes, ext

    def _save_live_image(self, value: Any, counter: int) -> str | None:
        ensure_dir(self.figures_dir)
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
                except binascii.Error:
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

        ext = _normalize_live_extension(ext)
        if ext is None:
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
        except Exception:
            return None
        if response.status_code >= 400:
            return None
        ext = _extension_from_value(response.headers.get("content-type")) or _extension_from_value(urlparse(url).path)
        return response.content, ext

    def _score_figure(
        self,
        topic: str,
        discovery: Discovery,
        evidences: list[Evidence],
        taxonomy: TaxonomyResult | None,
        cards: Cards | None,
        figure: FigureItem,
    ) -> FigureItem:
        paper_by_id = {paper.paper_id: paper for paper in discovery.papers}
        paper = paper_by_id.get(figure.paper_id)
        figure_text = " ".join(
            part
            for part in [figure.caption, figure.section or "", _string_value(figure.metadata.get("text"))]
            if part
        )
        paper_text = " ".join(part for part in [paper.title if paper else "", paper.abstract if paper else ""] if part)
        target = _target_section(figure, figure_text)
        text_words = _keywords(figure_text)
        score = 0.0
        reasons: list[str] = []
        topic_hits = sorted(text_words & _keywords(topic))
        if topic_hits:
            score += min(0.8, 0.25 * len(topic_hits))
            reasons.append(f"matches topic terms: {', '.join(topic_hits[:3])}")
        section_hits = sorted(text_words & _keywords(target))
        if section_hits:
            score += min(0.7, 0.18 * len(section_hits))
            reasons.append(f"matches section terms: {', '.join(section_hits[:3])}")
        high_terms = sorted(text_words & HIGH_VALUE_TERMS)
        if high_terms:
            score += min(1.2, 0.35 * len(high_terms))
            reasons.append(f"contains figure cues: {', '.join(high_terms[:3])}")
        if figure.caption.strip():
            score += 0.35
        else:
            score -= 1.0
            reasons.append("caption is empty")
        if paper and text_words & _keywords(paper_text):
            score += 0.25
        if _is_representative_for_section(figure.paper_id, target, taxonomy, cards, evidences):
            score += 0.7
            reasons.append("source paper is representative for this section")
        if figure.source == "mock":
            score += 0.5
        figure_type = _infer_figure_type(figure_text)
        if figure_type != "unknown":
            score += 0.2
        return figure.model_copy(
            update={
                "figure_type": figure.figure_type if figure.figure_type != "unknown" else figure_type,
                "relevance_score": round(max(score, 0.0), 3),
                "selected_for_section": target,
                "reason": "; ".join(reasons[:4]) or "general figure metadata match",
                "selected": False,
            }
        )

    def _sciverse(self) -> SciverseClient:
        if self.sciverse_client is None:
            self.sciverse_client = SciverseClient()
        return self.sciverse_client

    def _mineru(self) -> MinerUClient:
        if self.mineru_client is None:
            self.mineru_client = MinerUClient()
        return self.mineru_client


def _extract_candidate_figures(raw: Any) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    _collect_candidates(raw, candidates)
    for markdown in _string_values(_metadata_values(raw, {"markdown", "md", "content"})):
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
    for match in MARKDOWN_IMAGE_RE.finditer(markdown):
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
    for match in HTML_IMAGE_RE.finditer(markdown):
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


def _caption_from_context(before: str, after: str, paper_title: str) -> str:
    context = _clean_markdown_context(f"{before} {after}")
    for pattern in [
        r"\b(?:Fig\.?|Figure)\s*\d+[a-z]?\s*[:.\-]?\s*[^.?!\n]{8,220}[.?!]?",
        r"\bTABLE\s+[IVXLC\d]+\s*[:.\-]?\s*[^.?!\n]{8,220}[.?!]?",
    ]:
        matches = re.findall(pattern, context, flags=re.IGNORECASE)
        if matches:
            return _clean_text(matches[-1])
    section = _section_from_context(before)
    if section:
        return f"{section} figure from {paper_title}" if paper_title else f"{section} figure"
    return f"Figure from {paper_title}" if paper_title else "Extracted paper figure"


def _figure_label_from_context(before: str, after: str) -> str:
    context = _clean_markdown_context(f"{before} {after}")
    match = re.search(r"\b(?:Fig\.?|Figure)\s*\d+[a-z]?", context, flags=re.IGNORECASE)
    if match:
        return match.group(0)
    match = re.search(r"\bTABLE\s+[IVXLC\d]+", context, flags=re.IGNORECASE)
    return match.group(0) if match else ""


def _section_from_context(before: str) -> str:
    headings = re.findall(r"^#{1,6}\s+(.+?)\s*$", before, flags=re.MULTILINE)
    return _clean_markdown_context(headings[-1])[:120] if headings else ""


def _clean_markdown_context(value: str) -> str:
    value = MARKDOWN_IMAGE_RE.sub(" ", value)
    value = HTML_IMAGE_RE.sub(" ", value)
    value = re.sub(r"<[^>]+>", " ", value)
    value = re.sub(r"\|", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def _rank_markdown_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(candidates, key=lambda item: _candidate_text_score(_candidate_text(item)), reverse=True)


def _candidate_text_score(value: str) -> float:
    words = _keywords(value)
    score = len(words & HIGH_VALUE_TERMS) * 2.0
    if re.search(r"\b(?:Fig\.?|Figure|TABLE)\s*[IVXLC\d]+", value, flags=re.IGNORECASE):
        score += 1.0
    return score


def _image_value(raw: dict[str, Any]) -> Any:
    for key, value in raw.items():
        normalized = key.casefold().replace("-", "_")
        if normalized in {"image", "img", "image_path", "img_path", "image_url", "img_url", "figure_image", "figure_path", "path"}:
            return value
        if ("image" in normalized or normalized.startswith("img_")) and isinstance(value, (str, bytes, dict)):
            return value
    return None


def _first_field(raw: dict[str, Any], names: set[str]) -> Any:
    normalized_names = {name.casefold() for name in names}
    for key, value in raw.items():
        if key.casefold().replace("-", "_") in normalized_names and value not in (None, "", []):
            return value
    return None


def _candidate_text(candidate: dict[str, Any]) -> str:
    return " ".join(_clean_text(candidate.get(key)) for key in ["caption", "section", "label", "text"])


def _target_section(figure: FigureItem, text: str) -> str:
    words = _keywords(" ".join([figure.caption, figure.section or "", text]))
    if words & {"taxonomy", "overview"}:
        return "Taxonomy"
    if words & {"benchmark", "comparison", "evaluation", "performance", "result", "results"}:
        return "Method Comparison"
    if words & {"challenge", "future", "limitation", "limitations", "failure"}:
        return "Challenges and Future Directions"
    if words & {"architecture", "framework", "method", "model", "pipeline"}:
        return "Representative Methods"
    return figure.section or "Representative Methods"


def _is_representative_for_section(
    paper_id: str,
    section: str,
    taxonomy: TaxonomyResult | None,
    cards: Cards | None,
    evidences: list[Evidence],
) -> bool:
    if taxonomy and section == "Taxonomy":
        return any(paper_id in root.paper_ids for root in taxonomy.roots)
    if cards and section in {"Representative Methods", "Method Comparison"}:
        return any(card.paper_id == paper_id and (card.method or card.main_results) for card in cards.cards)
    if section == "Challenges and Future Directions":
        return any(e.paper_id == paper_id and e.claim_type == "limitation" for e in evidences)
    return False


def _infer_figure_type(text: str) -> str:
    words = _keywords(text)
    for figure_type, terms in FIGURE_TYPE_TERMS.items():
        if words & terms:
            return figure_type
    return "unknown"


def _dedupe_key(figure: FigureItem) -> str:
    caption = re.sub(r"\s+", " ", figure.caption.casefold()).strip()
    return f"caption:{caption}" if caption else f"path:{figure.image_path.casefold()}"


def _ordered_papers_for_figures(discovery: Discovery, taxonomy: TaxonomyResult | None) -> list[PaperRef]:
    paper_by_id = {paper.paper_id: paper for paper in discovery.papers}
    ordered_ids: list[str] = []
    if taxonomy is not None:
        for root in taxonomy.roots:
            ordered_ids.extend(root.paper_ids)
        for item in taxonomy.timeline:
            ordered_ids.append(item.paper_id)
    ordered: list[PaperRef] = []
    seen: set[str] = set()
    for paper_id in ordered_ids:
        paper = paper_by_id.get(paper_id)
        if paper is not None and paper_id not in seen:
            ordered.append(paper)
            seen.add(paper_id)
    for paper in discovery.papers:
        if paper.paper_id not in seen:
            ordered.append(paper)
            seen.add(paper.paper_id)
    return ordered


def _metadata_values(raw: Any, names: set[str]) -> list[Any]:
    normalized_names = {name.casefold() for name in names}
    values: list[Any] = []
    if isinstance(raw, dict):
        for key, value in raw.items():
            if key.casefold().replace("-", "_") in normalized_names and value not in (None, "", []):
                values.append(value)
            values.extend(_metadata_values(value, names))
    elif isinstance(raw, list):
        for item in raw:
            values.extend(_metadata_values(item, names))
    return values


def _text_from_sciverse_content(result: dict[str, Any]) -> str:
    for key in ["text", "markdown", "content"]:
        value = result.get(key)
        if isinstance(value, str):
            return value
    data = result.get("data")
    if isinstance(data, dict):
        for key in ["text", "markdown", "content"]:
            value = data.get(key)
            if isinstance(value, str):
                return value
    return data if isinstance(data, str) else ""


def _is_sciverse_resource_name(value: str) -> bool:
    if not value or "\\" in value or "://" in value or value.startswith("/"):
        return False
    if any(part in {"", ".", ".."} for part in value.split("/")):
        return False
    return Path(urlparse(value).path).suffix.casefold() in IMAGE_EXTENSIONS


def _string_values(values: list[Any]) -> list[str]:
    result: list[str] = []
    for value in values:
        text = _string_value(value)
        if text and text not in result:
            result.append(text)
    return result


def _string_value(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if value is not None and not isinstance(value, (dict, list, bytes)):
        return str(value).strip()
    return ""


def _clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", _string_value(value)).strip()


def _keywords(value: str) -> set[str]:
    return {
        word
        for word in re.findall(r"[a-z0-9]+", value.casefold())
        if len(word) > 2 and word not in {"the", "and", "for", "with", "from", "this", "that"}
    }


def _as_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _is_http_url(value: str) -> bool:
    parsed = urlparse(value)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _looks_like_base64_image(value: str) -> bool:
    if len(value) < 40 or len(value) % 4 != 0:
        return False
    return re.fullmatch(r"[A-Za-z0-9+/=\s]+", value) is not None


def _extension_from_value(value: Any) -> str | None:
    text = _string_value(value).casefold()
    if not text:
        return None
    if "jpeg" in text or text.endswith(".jpg"):
        return ".jpg"
    for ext in [".png", ".webp", ".svg", ".jpg"]:
        if ext.lstrip(".") in text or text.endswith(ext):
            return ext
    return Path(text).suffix.casefold() or None


def _normalize_live_extension(ext: str | None) -> str | None:
    if ext == ".jpeg":
        ext = ".jpg"
    return ext if ext in IMAGE_EXTENSIONS else None


def _infer_extension_from_bytes(data: bytes) -> str | None:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data.startswith(b"RIFF") and b"WEBP" in data[:16]:
        return ".webp"
    return None


def _mock_svg(topic: str, section: str, figure_type: str) -> str:
    safe_topic = html.escape(topic, quote=True)
    safe_section = html.escape(section, quote=True)
    safe_type = html.escape(figure_type.title(), quote=True)
    color = {"taxonomy": "#3b5bdb", "pipeline": "#257a45", "results": "#9a3412"}.get(figure_type, "#374151")
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="880" height="420" viewBox="0 0 880 420" role="img" aria-label="{safe_type} demo figure">
  <rect width="880" height="420" fill="#ffffff"/>
  <rect x="28" y="28" width="824" height="364" rx="10" fill="#f8fafc" stroke="#d1d5db"/>
  <text x="54" y="76" font-family="Arial, sans-serif" font-size="28" font-weight="700" fill="#111827">{safe_type}</text>
  <text x="54" y="110" font-family="Arial, sans-serif" font-size="17" fill="#4b5563">{safe_topic}</text>
  <g font-family="Arial, sans-serif" font-size="18" font-weight="700" fill="#111827">
    <rect x="76" y="168" width="180" height="78" rx="8" fill="#ffffff" stroke="{color}" stroke-width="3"/>
    <text x="108" y="216">Inputs</text>
    <rect x="350" y="168" width="180" height="78" rx="8" fill="#ffffff" stroke="{color}" stroke-width="3"/>
    <text x="390" y="216">{safe_type}</text>
    <rect x="624" y="168" width="180" height="78" rx="8" fill="#ffffff" stroke="{color}" stroke-width="3"/>
    <text x="658" y="216">Evidence</text>
  </g>
  <text x="54" y="332" font-family="Arial, sans-serif" font-size="16" fill="#4b5563">Mock figure for {safe_section}; not an extracted paper image.</text>
</svg>
"""
