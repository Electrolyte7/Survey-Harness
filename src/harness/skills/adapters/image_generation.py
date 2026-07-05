from __future__ import annotations

import base64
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
        session: Any | None = None,
    ) -> None:
        self.api_base_url = (api_base_url or os.getenv("OPENAI_IMAGE_API_BASE_URL") or "https://agiapi.cloud").rstrip("/")
        self.api_key = api_key or os.getenv("OPENAI_IMAGE_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.response_model = response_model or os.getenv("OPENAI_IMAGE_RESPONSE_MODEL", "gpt-5.5")
        self.image_model = image_model or os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-2")
        self.output_dir = Path(output_dir or os.getenv("IMAGE_ARTIFACT_DIR", ".harness/artifacts/images"))
        self.timeout = timeout or int(os.getenv("OPENAI_IMAGE_TIMEOUT_SECONDS", "120"))
        self.session = session or requests.Session()

    def generate_research_figure(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if not self.api_key:
            return {
                "ok": False,
                "error_type": "AuthError",
                "message": "OPENAI_IMAGE_API_KEY or OPENAI_API_KEY is not configured.",
                "retryable": False,
            }

        prompt = _research_prompt(arguments)
        payload = {
            "model": self.response_model,
            "input": prompt,
            "tools": [
                {
                    "type": "image_generation",
                    "model": self.image_model,
                    "size": arguments.get("size", "1024x1024"),
                }
            ],
        }
        quality = arguments.get("quality")
        if quality:
            payload["tools"][0]["quality"] = quality
        background = arguments.get("background")
        if background:
            payload["tools"][0]["background"] = background

        response = self._post_with_retry(payload)
        if response.status_code >= 400:
            return {
                "ok": False,
                "error_type": "HTTPError",
                "message": f"Image generation API HTTP {response.status_code}: {response.text}",
                "retryable": response.status_code in {429, 500, 502, 503, 504},
            }

        data = response.json()
        image_b64 = _extract_image_b64(data)
        if not image_b64:
            return {
                "ok": False,
                "error_type": "MalformedResponse",
                "message": "No image_generation_call result found in Responses API output.",
                "retryable": False,
                "raw_keys": sorted(data.keys()) if isinstance(data, dict) else [],
            }

        image_bytes = base64.b64decode(image_b64)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / _safe_filename(arguments.get("filename") or "research-figure.png")
        path.write_bytes(image_bytes)
        return {
            "ok": True,
            "artifact_path": str(path),
            "mime_type": "image/png",
            "bytes": len(image_bytes),
            "model": self.image_model,
            "response_model": self.response_model,
        }

    def _post_with_retry(self, payload: dict[str, Any]) -> Any:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        response = self.session.post(
            f"{self.api_base_url}/v1/responses",
            headers=headers,
            json=payload,
            timeout=self.timeout,
        )
        if response.status_code in {429, 500, 502, 503, 504}:
            time.sleep(2)
            response = self.session.post(
                f"{self.api_base_url}/v1/responses",
                headers=headers,
                json=payload,
                timeout=self.timeout,
            )
        return response


def build_image_generation_tools(client: ResearchImageClient | None = None) -> list[ToolSpec]:
    client = client or ResearchImageClient()
    return [
        ToolSpec(
            name="generate_research_figure",
            description=(
                "Generate a publication-style scientific figure, schematic, diagram, "
                "or conceptual illustration and save it as an image artifact."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "Scientific figure description."},
                    "filename": {"type": "string", "description": "Output filename, preferably .png."},
                    "size": {
                        "type": "string",
                        "enum": ["1024x1024", "1024x1536", "1536x1024"],
                        "description": "Output image size.",
                    },
                    "style": {
                        "type": "string",
                        "description": "Optional visual style, e.g. Nature-style schematic, clean vector-like diagram.",
                    },
                    "labels": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Important labels to include in the figure.",
                    },
                    "quality": {"type": "string", "description": "Optional image quality supported by the provider."},
                    "background": {"type": "string", "description": "Optional background setting supported by the provider."},
                },
                "required": ["prompt"],
            },
            handler=client.generate_research_figure,
        )
    ]


def _research_prompt(arguments: dict[str, Any]) -> str:
    labels = arguments.get("labels") or []
    labels_text = ""
    if labels:
        labels_text = " Include these exact labels where appropriate: " + ", ".join(str(label) for label in labels) + "."
    style = arguments.get("style") or "clean, publication-ready scientific figure"
    return (
        "Create a scientific figure for a research survey. "
        f"Style: {style}. "
        "Use clear composition, legible labels, neutral colors, and avoid decorative clutter. "
        f"Figure request: {arguments['prompt']}."
        f"{labels_text}"
    )


def _extract_image_b64(data: dict[str, Any]) -> str | None:
    for item in data.get("output", []) if isinstance(data, dict) else []:
        if isinstance(item, dict) and item.get("type") == "image_generation_call" and item.get("result"):
            return item["result"]
    return None


def _safe_filename(value: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip(".-")
    if not name:
        name = "research-figure.png"
    if not name.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
        name += ".png"
    return name
