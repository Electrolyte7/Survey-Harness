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

from ..schemas import EvidenceLedger, FigureCollection, FigureItem, Paper, PaperCollection, SynthesisOutput
from ..skills.adapters.mineru import MinerUClient
from ..skills.adapters.sciverse import SciverseClient
from ..utils.io import ensure_dir

TARGET_SECTIONS = [
    "Taxonomy of Existing Methods",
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
DATA_URI_RE = re.compile(r"^data:image/(?P<kind>png|jpe?g|webp|svg\+xml);base64,(?P<data>.+)$", re.I | re.S)
MARKDOWN_IMAGE_RE = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<src>[^)\s]+)(?:\s+\"[^\"]*\")?\)")
HTML_IMAGE_RE = re.compile(
    r"<img\b[^>]*\bsrc\s*=\s*(?P<quote>['\"]?)(?P<src>[^'\"\s>]+)(?P=quote)[^>]*>",
    re.IGNORECASE,
)
SCIVERSE_CONTENT_LIMIT = 60_000
MAX_SCIVERSE_PAPERS = 8
MAX_SCIVERSE_IMAGES_PER_PAPER = 4
MAX_LIVE_FIGURE_CANDIDATES = 24
FIGURE_IMAGE_EXTENSIONS = IMAGE_EXTENSIONS | {".svg"}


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
        papers: PaperCollection,
        evidence: EvidenceLedger,
        synthesis: SynthesisOutput | None = None,
    ) -> FigureCollection:
        try:
            figures = self._mock_figures(topic, papers) if self.force_mock else self._live_figures(topic, papers, synthesis)
        except Exception as exc:  # pragma: no cover - guard the pipeline boundary
            self.logger.warning("Figure extraction failed; continuing without figures: %s", exc)
            figures = []
        return self.select_figures(topic, papers, evidence, synthesis, figures)

    def select_figures(
        self,
        topic: str,
        papers: PaperCollection,
        evidence: EvidenceLedger,
        synthesis: SynthesisOutput | None,
        figures: FigureCollection | list[FigureItem],
    ) -> FigureCollection:
        raw_figures = figures.figures if isinstance(figures, FigureCollection) else figures
        deduped: list[FigureItem] = []
        seen: set[str] = set()
        for figure in raw_figures:
            key = _dedupe_key(figure)
            if key in seen:
                self.logger.info("Skipping duplicate figure candidate: %s", figure.figure_id)
                continue
            seen.add(key)
            deduped.append(figure)

        scored = [
            self._score_figure(topic, papers, evidence, synthesis, figure)
            for figure in deduped
        ]
        selected_ids: set[str] = set()
        used_sections: set[str] = set()
        for figure in sorted(scored, key=lambda item: item.relevance_score, reverse=True):
            target = figure.selected_for_section
            if len(selected_ids) >= 3:
                break
            if not target or target in used_sections:
                continue
            if not figure.caption.strip() or figure.relevance_score < 1.25:
                continue
            selected_ids.add(figure.figure_id)
            used_sections.add(target)

        final_figures = [
            figure.model_copy(update={"selected": figure.figure_id in selected_ids})
            for figure in scored
        ]
        return FigureCollection(topic=topic, figures=final_figures)

    def _mock_figures(self, topic: str, papers: PaperCollection) -> list[FigureItem]:
        ensure_dir(self.figures_dir)
        paper_ids = [paper.paper_id for paper in papers.papers] or ["mock_paper_001"]
        templates = [
            (
                "mock_figure_001.svg",
                "taxonomy",
                "Taxonomy of Existing Methods",
                f"Demo taxonomy overview figure for {topic}; generated by Survey-Harness mock mode.",
            ),
            (
                "mock_figure_002.svg",
                "pipeline",
                "Representative Methods",
                f"Demo method pipeline figure for {topic}; generated by Survey-Harness mock mode.",
            ),
            (
                "mock_figure_003.svg",
                "results",
                "Method Comparison",
                f"Demo evaluation comparison figure for {topic}; generated by Survey-Harness mock mode.",
            ),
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

    def clear_figures_dir(self) -> None:
        ensure_dir(self.figures_dir)
        removed = 0
        for path in self.figures_dir.iterdir():
            if path.is_file() and path.suffix.casefold() in FIGURE_IMAGE_EXTENSIONS:
                path.unlink()
                removed += 1
        if removed:
            self.logger.info("Cleared %s stale figure image(s) from %s.", removed, self.figures_dir)

    def _live_figures(
        self,
        topic: str,
        papers: PaperCollection,
        synthesis: SynthesisOutput | None = None,
    ) -> list[FigureItem]:
        figures: list[FigureItem] = []
        counter = 1
        for paper in _ordered_papers_for_figures(papers, synthesis):
            for result in self._mineru_results_for_paper(paper):
                extracted, counter = self._figures_from_mineru_result(paper, result, counter)
                figures.extend(extracted)
            if len(figures) >= MAX_LIVE_FIGURE_CANDIDATES:
                break
            extracted, counter = self._sciverse_figures_for_paper(paper, counter)
            figures.extend(extracted)
            if len(figures) >= MAX_LIVE_FIGURE_CANDIDATES:
                figures = figures[:MAX_LIVE_FIGURE_CANDIDATES]
                break
        if not figures:
            self.logger.info("No live figures were extracted for topic: %s", topic)
        return figures

    def _mineru_results_for_paper(self, paper: Paper) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for value in _metadata_values(paper.metadata, {"mineru_result", "mineru_output", "mineru", "figures"}):
            if isinstance(value, dict):
                results.append(value)
            elif isinstance(value, list):
                results.append({"figures": value})

        task_ids = _string_values(_metadata_values(paper.metadata, {"mineru_task_id", "task_id", "result_id"}))
        for task_id in task_ids:
            try:
                result = self._client().get_result({"task_id": task_id, "download": True})
                if result.get("ok", True):
                    results.append(result)
                else:
                    self.logger.warning("MinerU get_result failed for %s: %s", paper.paper_id, result.get("message"))
            except Exception as exc:
                self.logger.warning("MinerU get_result failed for %s: %s", paper.paper_id, exc)

        for path in _paper_pdf_paths(paper):
            try:
                result = self._client().parse_file({"file_path": str(path), "poll": True})
                if result.get("ok", True):
                    results.append(result)
                else:
                    self.logger.warning("MinerU parse_file failed for %s: %s", paper.paper_id, result.get("message"))
            except Exception as exc:
                self.logger.warning("MinerU parse_file failed for %s: %s", paper.paper_id, exc)

        for url in _paper_pdf_urls(paper):
            try:
                result = self._client().parse_url({"url": url, "poll": True})
                if result.get("ok", True):
                    results.append(result)
                else:
                    self.logger.warning("MinerU parse_url failed for %s: %s", paper.paper_id, result.get("message"))
            except Exception as exc:
                self.logger.warning("MinerU parse_url failed for %s: %s", paper.paper_id, exc)

        if not results:
            doc_id = _paper_doc_id(paper)
            if doc_id:
                self.logger.info(
                    "No MinerU/PDF input found for paper %s; trying Sciverse content doc_id=%s.",
                    paper.paper_id,
                    doc_id,
                )
            else:
                self.logger.info("No MinerU or Sciverse input found for paper %s.", paper.paper_id)
        return results

    def _client(self) -> MinerUClient:
        if self.mineru_client is None:
            self.mineru_client = MinerUClient()
        return self.mineru_client

    def _sciverse(self) -> SciverseClient:
        if self.sciverse_client is None:
            self.sciverse_client = SciverseClient()
        return self.sciverse_client

    def _figures_from_mineru_result(
        self,
        paper: Paper,
        result: dict[str, Any],
        counter_start: int,
    ) -> tuple[list[FigureItem], int]:
        ensure_dir(self.figures_dir)
        candidates = _extract_candidate_figures(result)
        figures: list[FigureItem] = []
        counter = counter_start
        for candidate in candidates:
            saved_path = self._save_live_image(candidate.get("image"), counter)
            if not saved_path:
                continue
            figure_id = f"figure_{counter:03d}"
            figure_type = _infer_figure_type(_candidate_text(candidate))
            figures.append(
                FigureItem(
                    figure_id=figure_id,
                    paper_id=paper.paper_id,
                    image_path=saved_path,
                    caption=_clean_text(candidate.get("caption")),
                    page=_as_int(candidate.get("page")),
                    section=_clean_text(candidate.get("section")) or None,
                    source="mineru",
                    figure_type=figure_type,
                    metadata={
                        "label": _clean_text(candidate.get("label")),
                        "text": _clean_text(candidate.get("text")),
                    },
                )
            )
            counter += 1
        return figures, counter

    def _sciverse_figures_for_paper(self, paper: Paper, counter_start: int) -> tuple[list[FigureItem], int]:
        ensure_dir(self.figures_dir)
        doc_id = _paper_doc_id(paper)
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
            self.logger.warning("Sciverse read_content failed for %s: %s", paper.paper_id, result.get("message"))
            return [], counter_start

        markdown = _text_from_sciverse_content(result)
        candidates = _figures_from_markdown(markdown, paper_title=paper.title)
        self.logger.info(
            "Sciverse content for %s doc_id=%s contained %s image reference(s).",
            paper.paper_id,
            doc_id,
            len(candidates),
        )
        if not candidates:
            return [], counter_start

        selected_candidates = _rank_markdown_candidates(candidates)[:MAX_SCIVERSE_IMAGES_PER_PAPER]
        figures: list[FigureItem] = []
        counter = counter_start
        skipped = 0
        for candidate in selected_candidates:
            resource_name = _clean_text(candidate.get("image"))
            if not _is_sciverse_resource_name(resource_name):
                skipped += 1
                continue
            resource = self._download_sciverse_resource(resource_name)
            if resource is None:
                skipped += 1
                continue
            image_bytes, ext = resource
            saved_path = self._save_live_image({"bytes": image_bytes, "type": ext}, counter)
            if not saved_path:
                skipped += 1
                continue
            figure_id = f"figure_{counter:03d}"
            figure_type = _infer_figure_type(_candidate_text(candidate))
            figures.append(
                FigureItem(
                    figure_id=figure_id,
                    paper_id=paper.paper_id,
                    image_path=saved_path,
                    caption=_clean_text(candidate.get("caption")) or f"Figure from {paper.title}",
                    page=_as_int(candidate.get("page")),
                    section=_clean_text(candidate.get("section")) or None,
                    source="sciverse",
                    figure_type=figure_type,
                    metadata={
                        "doc_id": doc_id,
                        "resource_name": resource_name,
                        "label": _clean_text(candidate.get("label")),
                        "text": _clean_text(candidate.get("text")),
                    },
                )
            )
            counter += 1

        self.logger.info(
            "Sciverse figure extraction for %s saved %s image(s), skipped %s.",
            paper.paper_id,
            len(figures),
            skipped,
        )
        return figures, counter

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
            self.logger.warning("Sciverse resource had no image bytes: %s", resource_name)
            return None
        ext = _normalize_live_extension(
            _extension_from_value(result.get("mime_type")) or _extension_from_value(resource_name)
        )
        if ext is None:
            self.logger.info("Skipping Sciverse resource with unsupported image type: %s", resource_name)
            return None
        return image_bytes, ext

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

        ext = _normalize_live_extension(ext)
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
        content = response.content
        ext = _extension_from_value(response.headers.get("content-type")) or _extension_from_value(urlparse(url).path)
        return content, ext

    def _score_figure(
        self,
        topic: str,
        papers: PaperCollection,
        evidence: EvidenceLedger,
        synthesis: SynthesisOutput | None,
        figure: FigureItem,
    ) -> FigureItem:
        paper_by_id = {paper.paper_id: paper for paper in papers.papers}
        paper = paper_by_id.get(figure.paper_id)
        figure_text = " ".join(
            part
            for part in [
                figure.caption,
                figure.section or "",
                _string_value(figure.metadata.get("text")),
            ]
            if part
        )
        paper_text = " ".join(part for part in [paper.title if paper else "", paper.abstract if paper else ""] if part)
        target = _target_section(figure, figure_text)
        text_words = _keywords(figure_text)
        paper_words = _keywords(paper_text)
        topic_words = _keywords(topic)
        section_words = _keywords(target)
        high_terms = sorted(text_words & HIGH_VALUE_TERMS)

        score = 0.0
        reasons: list[str] = []
        topic_hits = sorted(text_words & topic_words)
        if topic_hits:
            score += min(0.8, 0.25 * len(topic_hits))
            reasons.append(f"matches topic terms: {', '.join(topic_hits[:3])}")
        elif paper_words & topic_words:
            score += 0.15
        section_hits = sorted(text_words & section_words)
        if section_hits:
            score += min(0.7, 0.18 * len(section_hits))
            reasons.append(f"matches section terms: {', '.join(section_hits[:3])}")
        if high_terms:
            score += min(1.2, 0.35 * len(high_terms))
            reasons.append(f"contains figure cues: {', '.join(high_terms[:3])}")
        if figure.caption.strip():
            score += 0.35
        else:
            score -= 1.0
            reasons.append("caption is empty")
        if 0 < len(figure.caption.strip()) < 18:
            score -= 0.35
            reasons.append("caption is very short")
        if paper and text_words & paper_words:
            score += 0.25
        if _is_representative_for_section(figure.paper_id, target, evidence, synthesis):
            score += 0.7
            reasons.append("source paper is representative for this section")

        figure_type = _infer_figure_type(figure_text)
        if figure_type != "unknown":
            score += 0.2
        if figure.source == "mock":
            score += 0.15

        reason = "; ".join(reasons[:4]) or "general figure metadata match"
        return figure.model_copy(
            update={
                "figure_type": figure.figure_type if figure.figure_type != "unknown" else figure_type,
                "relevance_score": round(max(score, 0.0), 3),
                "selected_for_section": target,
                "reason": reason,
                "selected": False,
            }
        )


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
        caption = match.group("alt").strip()
        before = markdown[max(0, match.start() - 700) : match.start()]
        after = markdown[match.end() : match.end() + 700]
        context = _clean_markdown_context(f"{before} {after}")
        caption = caption or _caption_from_context(before, after, paper_title)
        candidates.append(
            {
                "image": match.group("src"),
                "caption": caption,
                "section": _section_from_context(before),
                "label": _figure_label_from_context(before, after),
                "text": context,
            }
        )
    for match in HTML_IMAGE_RE.finditer(markdown):
        before = markdown[max(0, match.start() - 700) : match.start()]
        after = markdown[match.end() : match.end() + 700]
        context = _clean_markdown_context(f"{before} {after}")
        candidates.append(
            {
                "image": match.group("src"),
                "caption": _caption_from_context(before, after, paper_title),
                "section": _section_from_context(before),
                "label": _figure_label_from_context(before, after),
                "text": context,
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

    sentence = _best_context_sentence(context)
    if sentence:
        return sentence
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
    if not headings:
        return ""
    return _clean_markdown_context(headings[-1])[:120]


def _best_context_sentence(context: str) -> str:
    sentences = re.split(r"(?<=[.?!])\s+", context)
    ranked = sorted(
        (_clean_text(sentence) for sentence in sentences),
        key=lambda sentence: _candidate_text_score(sentence),
        reverse=True,
    )
    for sentence in ranked:
        if 25 <= len(sentence) <= 220 and _candidate_text_score(sentence) > 0:
            return sentence
    return ""


def _clean_markdown_context(value: str) -> str:
    value = MARKDOWN_IMAGE_RE.sub(" ", value)
    value = HTML_IMAGE_RE.sub(" ", value)
    value = re.sub(r"<[^>]+>", " ", value)
    value = re.sub(r"\|", " ", value)
    value = re.sub(r"!\[[^\]]*\]\([^)]+\)", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def _rank_markdown_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(candidates, key=lambda item: _candidate_text_score(_candidate_text(item)), reverse=True)


def _candidate_text_score(value: str) -> float:
    words = _keywords(value)
    score = len(words & HIGH_VALUE_TERMS) * 2.0
    score += len(words & {"world", "models", "latent", "dynamics", "planning", "agent", "agents"}) * 0.6
    if re.search(r"\b(?:Fig\.?|Figure|TABLE)\s*[IVXLC\d]+", value, flags=re.IGNORECASE):
        score += 1.0
    return score


def _image_value(raw: dict[str, Any]) -> Any:
    for key, value in raw.items():
        normalized = key.casefold().replace("-", "_")
        if normalized in {
            "image",
            "img",
            "image_path",
            "img_path",
            "image_url",
            "img_url",
            "figure_image",
            "figure_path",
            "path",
        }:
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
        return "Taxonomy of Existing Methods"
    if words & {"benchmark", "comparison", "evaluation", "performance", "result", "results"}:
        return "Method Comparison"
    if words & {"challenge", "future", "limitation", "limitations", "failure"}:
        return "Challenges and Future Directions"
    if words & {"architecture", "framework", "method", "model", "pipeline"}:
        return "Representative Methods"
    if figure.section:
        normalized = figure.section.casefold()
        for section in TARGET_SECTIONS:
            if section.casefold() in normalized or normalized in section.casefold():
                return section
    return "Representative Methods"


def _is_representative_for_section(
    paper_id: str,
    section: str,
    evidence: EvidenceLedger,
    synthesis: SynthesisOutput | None,
) -> bool:
    if synthesis is None:
        return False
    if section == "Taxonomy of Existing Methods":
        return any(paper_id in item.representative_paper_ids for item in synthesis.taxonomy)
    if section in {"Representative Methods", "Method Comparison"}:
        return any(paper_id in item.representative_paper_ids for item in synthesis.method_comparison)
    if section == "Challenges and Future Directions":
        evidence_to_paper = {item.evidence_id: item.paper_id for item in evidence.evidence}
        challenge_papers = {
            evidence_to_paper[evidence_id]
            for item in synthesis.open_challenges
            for evidence_id in item.evidence_ids
            if evidence_id in evidence_to_paper
        }
        return paper_id in challenge_papers
    return False


def _infer_figure_type(text: str) -> str:
    words = _keywords(text)
    for figure_type, terms in FIGURE_TYPE_TERMS.items():
        if words & terms:
            return figure_type
    return "unknown"


def _dedupe_key(figure: FigureItem) -> str:
    caption = re.sub(r"\s+", " ", figure.caption.casefold()).strip()
    if caption:
        return f"caption:{caption}"
    return f"path:{figure.image_path.casefold()}"


def _ordered_papers_for_figures(
    papers: PaperCollection,
    synthesis: SynthesisOutput | None,
) -> list[Paper]:
    paper_by_id = {paper.paper_id: paper for paper in papers.papers}
    ordered_ids: list[str] = []
    if synthesis is not None:
        for item in synthesis.taxonomy:
            ordered_ids.extend(item.representative_paper_ids)
        for item in synthesis.method_comparison:
            ordered_ids.extend(item.representative_paper_ids)
    ordered: list[Paper] = []
    seen: set[str] = set()
    for paper_id in ordered_ids:
        paper = paper_by_id.get(paper_id)
        if paper is not None and paper_id not in seen:
            ordered.append(paper)
            seen.add(paper_id)
    for paper in papers.papers:
        if paper.paper_id not in seen:
            ordered.append(paper)
            seen.add(paper.paper_id)
    return ordered[:MAX_SCIVERSE_PAPERS]


def _paper_doc_id(paper: Paper) -> str | None:
    values = _string_values(_metadata_values(paper.metadata, {"doc_id", "document_id"}))
    return values[0] if values else None


def _paper_pdf_paths(paper: Paper) -> list[Path]:
    paths: list[Path] = []
    for value in _string_values(_metadata_values(paper.metadata, {"pdf_path", "file_path", "local_pdf", "paper_path"})):
        path = Path(value).expanduser()
        if path.suffix.casefold() == ".pdf" and path.exists():
            paths.append(path.resolve())
    return _unique_paths(paths)


def _paper_pdf_urls(paper: Paper) -> list[str]:
    urls = _string_values(_metadata_values(paper.metadata, {"pdf_url", "download_url", "source_url"}))
    if paper.url and _looks_like_pdf_url(paper.url):
        urls.append(paper.url)
    return _unique_strings([url for url in urls if _is_http_url(url) and _looks_like_pdf_url(url)])


def _metadata_values(raw: Any, names: set[str]) -> list[Any]:
    normalized_names = {name.casefold() for name in names}
    values: list[Any] = []
    if isinstance(raw, dict):
        for key, value in raw.items():
            normalized = key.casefold().replace("-", "_")
            if normalized in normalized_names and value not in (None, "", []):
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
    if isinstance(data, str):
        return data
    return ""


def _is_sciverse_resource_name(value: str) -> bool:
    if not value or "\\" in value or "://" in value or value.startswith("/"):
        return False
    if any(part in {"", ".", ".."} for part in value.split("/")):
        return False
    suffix = Path(urlparse(value).path).suffix.casefold()
    return suffix in IMAGE_EXTENSIONS


def _string_values(values: list[Any]) -> list[str]:
    result: list[str] = []
    for value in values:
        text = _string_value(value)
        if text:
            result.append(text)
    return _unique_strings(result)


def _string_value(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if value is not None and not isinstance(value, (dict, list, bytes)):
        return str(value).strip()
    return ""


def _clean_text(value: Any) -> str:
    text = _string_value(value)
    return re.sub(r"\s+", " ", text).strip()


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


def _looks_like_pdf_url(value: str) -> bool:
    parsed = urlparse(value)
    path = parsed.path.casefold()
    return path.endswith(".pdf") or "/pdf" in path or "pdf" in parsed.query.casefold()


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
    if data.lstrip().startswith(b"<svg"):
        return ".svg"
    return None


def _unique_strings(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _unique_paths(values: list[Path]) -> list[Path]:
    seen: set[Path] = set()
    result: list[Path] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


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
  <g stroke="{color}" stroke-width="4" fill="none" stroke-linecap="round" stroke-linejoin="round">
    <path d="M260 207 L340 207"/>
    <path d="M330 195 L342 207 L330 219"/>
    <path d="M534 207 L614 207"/>
    <path d="M604 195 L616 207 L604 219"/>
  </g>
  <text x="54" y="332" font-family="Arial, sans-serif" font-size="16" fill="#4b5563">Mock figure for {safe_section}; not an extracted paper image.</text>
</svg>
"""
