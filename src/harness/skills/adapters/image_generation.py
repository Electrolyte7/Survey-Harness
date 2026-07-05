from __future__ import annotations

import base64
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import requests

from ..types import ToolSpec


class ResearchImageClient:
    def __init__(
        self,
        api_base_url: str | None = None,
        api_key: str | None = None,
        response_model: str | None = None,
        image_model: str | None = None,
        output_dir: Path | str | None = None,
        timeout: int | None = None,
        api_style: str | None = None,
        image_response_format: str | None = None,
        session: Any | None = None,
    ) -> None:
        self.api_base_url = (api_base_url or os.getenv("OPENAI_IMAGE_API_BASE_URL") or "https://api.openai.com").rstrip("/")
        self.api_key = api_key or os.getenv("OPENAI_IMAGE_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.response_model = response_model or os.getenv("OPENAI_IMAGE_RESPONSE_MODEL", "gpt-5.5")
        self.image_model = image_model or os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-2")
        self.output_dir = Path(output_dir or os.getenv("IMAGE_ARTIFACT_DIR", ".harness/artifacts/images"))
        self.timeout = timeout or int(os.getenv("OPENAI_IMAGE_TIMEOUT_SECONDS") or os.getenv("OPENAI_IMAGE_TIMEOUT") or "120")
        self.api_style = (api_style or os.getenv("OPENAI_IMAGE_API_STYLE") or "responses").strip().lower()
        self.image_response_format = (
            image_response_format or os.getenv("OPENAI_IMAGE_RESPONSE_FORMAT") or "b64_json"
        ).strip()
        self.default_size = os.getenv("OPENAI_IMAGE_SIZE") or "1024x1024"
        self.default_quality = os.getenv("OPENAI_IMAGE_QUALITY") or "auto"
        self.session = session or requests.Session()

    def generate_research_figure(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if not self.api_key:
            return {
                "ok": False,
                "error_type": "AuthError",
                "message": "OPENAI_IMAGE_API_KEY or OPENAI_API_KEY is not configured.",
                "retryable": False,
            }
        if not str(arguments.get("prompt") or "").strip():
            return {
                "ok": False,
                "error_type": "ValidationError",
                "message": "prompt is required.",
                "retryable": False,
            }

        prompt = _research_prompt(arguments)
        if self.api_style in {"images", "image", "generations", "images_api"}:
            payload = _images_payload(self.image_model, prompt, arguments, self.image_response_format)
            response = self._post_images_with_retry(payload)
        else:
            payload = _responses_payload(self.response_model, self.image_model, prompt, arguments)
            response = self._post_responses_with_retry(payload)
        if response.status_code >= 400:
            return {
                "ok": False,
                "error_type": "HTTPError",
                "message": f"Image generation API HTTP {response.status_code}: {response.text}",
                "retryable": response.status_code in {429, 500, 502, 503, 504},
            }

        data = response.json()
        image_b64 = _extract_image_b64(data)
        image_url = _extract_image_url(data)
        if not image_b64 and not image_url:
            return {
                "ok": False,
                "error_type": "MalformedResponse",
                "message": "No image bytes found in image generation API output.",
                "retryable": False,
                "raw_keys": sorted(data.keys()) if isinstance(data, dict) else [],
            }

        image_bytes = base64.b64decode(image_b64) if image_b64 else self._download_image(image_url)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / _safe_filename(arguments.get("filename") or "research-figure.png")
        path.write_bytes(image_bytes)
        prompt_path = path.with_suffix(path.suffix + ".prompt.json")
        prompt_path.write_text(json.dumps({"payload": payload}, ensure_ascii=False, indent=2), encoding="utf-8")
        return {
            "ok": True,
            "artifact_path": str(path),
            "prompt_path": str(prompt_path),
            "mime_type": "image/png",
            "bytes": len(image_bytes),
            "model": self.image_model,
            "response_model": self.response_model,
            "source_url": image_url,
        }

    def _download_image(self, url: str | None) -> bytes:
        if not url:
            return b""
        response = self.session.get(url, timeout=self.timeout)
        if response.status_code >= 400:
            raise requests.HTTPError(f"Image download failed HTTP {response.status_code}: {response.text}")
        return response.content

    def _post_responses_with_retry(self, payload: dict[str, Any]) -> Any:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        response = self.session.post(
            _api_url(self.api_base_url, "responses"),
            headers=headers,
            json=payload,
            timeout=self.timeout,
        )
        if response.status_code in {429, 500, 502, 503, 504}:
            time.sleep(2)
            response = self.session.post(
                _api_url(self.api_base_url, "responses"),
                headers=headers,
                json=payload,
                timeout=self.timeout,
            )
        return response

    def _post_images_with_retry(self, payload: dict[str, Any]) -> Any:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        image_path = str(payload.pop("_input_image_path", "") or "").strip()
        endpoint = "edits" if image_path else "generations"
        files = _image_files(image_path) if image_path else None
        body_key = "data" if files else "json"
        response = self.session.post(
            _api_url(self.api_base_url, f"images/{endpoint}"),
            headers=headers,
            **{body_key: payload},
            files=files,
            timeout=self.timeout,
        )
        if response.status_code in {429, 500, 502, 503, 504}:
            time.sleep(2)
            response = self.session.post(
                _api_url(self.api_base_url, f"images/{endpoint}"),
                headers=headers,
                **{body_key: payload},
                files=files,
                timeout=self.timeout,
            )
        _close_files(files)
        return response


def build_image_generation_tools(client: ResearchImageClient | None = None) -> list[ToolSpec]:
    client = client or ResearchImageClient()
    return [
        ToolSpec(
            name="generate_research_figure",
            description=(
                "Generate a publication-style figure for an academic literature review or survey paper. "
                "Use for taxonomy diagrams, PRISMA-style screening flows, trend timelines, framework schematics, "
                "pipeline diagrams, comparison maps, evidence-to-gap diagrams, and conceptual illustrations. "
                "Provide evidence_ids, caption, and constraints when factual labels must be grounded."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "Concrete scientific figure request."},
                    "figure_type": {
                        "type": "string",
                        "enum": [
                            "conceptual",
                            "taxonomy",
                            "prisma_flow",
                            "timeline",
                            "framework",
                            "pipeline",
                            "comparison_matrix",
                            "landscape_map",
                            "evidence_gap_map",
                        ],
                    },
                    "survey_topic": {"type": "string"},
                    "paper_context": {"type": "string"},
                    "key_findings": {"type": "array", "items": {"type": "string"}},
                    "taxonomy_nodes": {"type": "array", "items": {"type": "string"}},
                    "caption": {"type": "string"},
                    "input_image_path": {
                        "type": "string",
                        "description": "Optional local reference image path; when set, the image API edit endpoint is used.",
                    },
                    "visual_goal": {"type": "string"},
                    "audience": {"type": "string"},
                    "evidence_ids": {"type": "array", "items": {"type": "string"}},
                    "panel_plan": {"type": "array", "items": {"type": "string"}},
                    "layout": {"type": "string"},
                    "must_include": {"type": "array", "items": {"type": "string"}},
                    "must_not_include": {"type": "array", "items": {"type": "string"}},
                    "caption_style": {"type": "string"},
                    "figure_spec": {"type": "object"},
                    "constraints": {"type": "array", "items": {"type": "string"}},
                    "filename": {"type": "string"},
                    "size": {"type": "string", "enum": ["1024x1024", "1024x1536", "1536x1024"]},
                    "style": {"type": "string"},
                    "labels": {"type": "array", "items": {"type": "string"}},
                    "quality": {"type": "string"},
                    "background": {"type": "string"},
                },
                "required": ["prompt"],
            },
            handler=client.generate_research_figure,
            group="visualization",
            stage_tags=("synthesize", "export"),
        )
    ]


def _research_prompt(arguments: dict[str, Any]) -> str:
    figure_type = str(arguments.get("figure_type") or "conceptual")
    style = arguments.get("style") or "clean, publication-ready scientific figure"
    parts = [
        "Create a scientific figure for an academic literature review or survey paper.",
        f"Figure type: {figure_type}.",
        f"Figure pattern guidance: {_figure_type_guidance(figure_type)}",
        f"Style: {style}.",
        "Use a professional journal-article aesthetic: clean hierarchy, aligned layout, legible labels, neutral colors, and no decorative clutter.",
        "Do not fabricate citations, author names, benchmark numbers, or model names unless they are explicitly provided.",
        "Use only user-provided concepts, evidence anchors, labels, and constraints for factual details.",
        "If precise evidence is missing, create a conceptual schematic instead of inventing data.",
        f"Figure request: {arguments['prompt']}.",
    ]
    optional_fields = [
        ("Survey topic", arguments.get("survey_topic")),
        ("Paper context", arguments.get("paper_context")),
        ("Figure planning spec", _planning_summary(arguments)),
        ("Visual goal", arguments.get("visual_goal")),
        ("Audience", arguments.get("audience")),
        ("Evidence ids to preserve", _join_list(arguments.get("evidence_ids"))),
        ("Panel plan", _join_list(arguments.get("panel_plan"))),
        ("Layout", arguments.get("layout")),
        ("Must include", _join_list(arguments.get("must_include"))),
        ("Must not include", _join_list(arguments.get("must_not_include"))),
        ("Caption style", arguments.get("caption_style")),
        ("Figure spec", _format_spec(arguments.get("figure_spec"))),
        ("Key findings", _join_list(arguments.get("key_findings"))),
        ("Taxonomy nodes", _join_list(arguments.get("taxonomy_nodes"))),
        ("Caption intent", arguments.get("caption")),
        ("Scientific constraints", _join_list(arguments.get("constraints"))),
    ]
    for label, value in optional_fields:
        if value:
            parts.append(f"{label}: {value}.")
    labels = arguments.get("labels") or []
    if labels:
        parts.append("Include these exact labels where appropriate: " + ", ".join(str(label) for label in labels) + ".")
    return " ".join(parts)


def _responses_payload(
    response_model: str,
    image_model: str,
    prompt: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    payload = {
        "model": response_model,
        "input": prompt,
        "tools": [
            {
                "type": "image_generation",
            "model": image_model,
            "size": arguments.get("size", os.getenv("OPENAI_IMAGE_SIZE") or "1024x1024"),
            }
        ],
    }
    for key in ["quality", "background"]:
        if arguments.get(key):
            payload["tools"][0][key] = arguments[key]
    return payload


def _api_url(api_base_url: str, path: str) -> str:
    base = api_base_url.rstrip("/")
    suffix = path.lstrip("/")
    if base.endswith("/v1"):
        return f"{base}/{suffix}"
    return f"{base}/v1/{suffix}"


def _images_payload(
    image_model: str,
    prompt: str,
    arguments: dict[str, Any],
    response_format: str,
) -> dict[str, Any]:
    payload = {
        "model": image_model,
        "prompt": prompt,
        "n": str(arguments.get("n") or "1"),
        "size": arguments.get("size") or os.getenv("OPENAI_IMAGE_SIZE") or "1024x1024",
        "quality": arguments.get("quality") or os.getenv("OPENAI_IMAGE_QUALITY") or "auto",
        "response_format": arguments.get("response_format") or response_format,
    }
    if arguments.get("background"):
        payload["background"] = arguments["background"]
    if arguments.get("input_image_path"):
        payload["_input_image_path"] = str(arguments["input_image_path"])
    return payload


def _image_files(image_path: str) -> list[tuple[str, tuple[str, Any, str]]]:
    path = Path(image_path)
    mime_type = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }.get(path.suffix.lower(), "image/png")
    return [("image", (path.name, path.open("rb"), mime_type))]


def _close_files(files: list[tuple[str, tuple[str, Any, str]]] | None) -> None:
    for _, (_, handle, _) in files or []:
        handle.close()


def _figure_type_guidance(figure_type: str) -> str:
    templates = {
        "taxonomy": "Build a hierarchical taxonomy with grouped categories, clear parent-child relations, and concise method labels.",
        "prisma_flow": "Build a PRISMA-style literature screening flow with records, filters, exclusions, and included studies as editable-looking boxes and arrows.",
        "timeline": "Build a chronological trend figure that shows phases, milestones, and method evolution over time.",
        "framework": "Build a conceptual framework diagram that shows core constructs, relationships, inputs, outputs, and feedback loops.",
        "pipeline": "Build a workflow pipeline with ordered stages, data artifacts, decision points, and quality checks.",
        "comparison_matrix": "Build a compact comparison matrix or quadrant map with explicit axes, categories, and trade-offs.",
        "landscape_map": "Build a research landscape map that clusters themes, methods, tasks, and open directions.",
        "evidence_gap_map": "Build an evidence-to-gap map connecting findings, limitations, and future research opportunities.",
        "conceptual": "Build a conceptual schematic that turns the survey argument into a clear visual explanation.",
    }
    return templates.get(figure_type, templates["conceptual"])


def _planning_summary(arguments: dict[str, Any]) -> str:
    planning_keys = {
        "visual_goal",
        "audience",
        "evidence_ids",
        "panel_plan",
        "layout",
        "must_include",
        "must_not_include",
        "caption_style",
        "figure_spec",
    }
    if not any(arguments.get(key) for key in planning_keys):
        return ""
    return (
        "Use the following lightweight plan to choose composition before rendering. "
        "Prefer taxonomy, timeline, gap-map, pipeline, or comparison-matrix layouts when they fit the evidence."
    )


def _join_list(value: Any) -> str:
    if not value:
        return ""
    if isinstance(value, list):
        return ", ".join(str(item) for item in value if str(item).strip())
    return str(value)


def _format_spec(value: Any) -> str:
    if not value:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def _extract_image_b64(data: dict[str, Any]) -> str | None:
    for item in data.get("output", []) if isinstance(data, dict) else []:
        if isinstance(item, dict) and item.get("type") == "image_generation_call" and item.get("result"):
            return item["result"]
    for item in data.get("data", []) if isinstance(data, dict) else []:
        if isinstance(item, dict) and item.get("b64_json"):
            return item["b64_json"]
    return None


def _extract_image_url(data: dict[str, Any]) -> str | None:
    for item in data.get("data", []) if isinstance(data, dict) else []:
        if isinstance(item, dict) and item.get("url"):
            return item["url"]
    return None


def _safe_filename(value: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip(".-")
    if not name:
        name = "research-figure.png"
    if not name.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
        name += ".png"
    return name
