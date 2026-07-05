from __future__ import annotations

import base64
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import requests

from ..utils.io import ensure_dir


class GPTImageClientError(RuntimeError):
    def __init__(self, message: str, *, metadata: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.metadata = metadata or {}


class GPTImageClient:
    def __init__(
        self,
        api_key: str,
        model: str = "gpt-image-2",
        timeout: int = 120,
        base_url: str | None = None,
        response_format: str = "b64_json",
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.timeout = timeout
        self.response_format = response_format
        self.client = None
        if response_format == "url":
            return
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise GPTImageClientError(
                "OpenAI Python SDK is not installed. Run `python -m pip install -r requirements.txt`.",
                metadata={
                    "sdk_available": False,
                    "model": model,
                    "base_url": base_url or "",
                    "timeout": timeout,
                    "response_format": response_format,
                },
            ) from exc

        kwargs: dict[str, object] = {"api_key": api_key, "timeout": timeout}
        if base_url:
            kwargs["base_url"] = base_url
        self.client = OpenAI(**kwargs)

    def generate(
        self,
        prompt: str,
        output_path: Path,
        size: str = "1536x1024",
        quality: str = "medium",
        style_reference_path: Path | None = None,
    ) -> Path:
        output_path = Path(output_path)
        ensure_dir(output_path.parent)
        if self.response_format == "url":
            return self._raw_url_image(prompt, output_path, size, quality, style_reference_path)
        if style_reference_path is not None:
            return self._edit_with_reference(prompt, output_path, style_reference_path, size, quality)
        return self._generate_from_prompt(prompt, output_path, size, quality)

    def _generate_from_prompt(
        self,
        prompt: str,
        output_path: Path,
        size: str,
        quality: str,
    ) -> Path:
        result = self.client.images.generate(
            model=self.model,
            prompt=prompt,
            size=size,
            quality=quality,
            output_format="png",
        )
        output_path.write_bytes(
            base64.b64decode(self._image_base64(result, operation="generate", size=size, quality=quality))
        )
        return output_path

    def _edit_with_reference(
        self,
        prompt: str,
        output_path: Path,
        style_reference_path: Path,
        size: str,
        quality: str,
    ) -> Path:
        with ExitStack() as stack:
            image_file = stack.enter_context(Path(style_reference_path).open("rb"))
            result = self.client.images.edit(
                model=self.model,
                image=[image_file],
                prompt=prompt,
                size=size,
                quality=quality,
                output_format="png",
            )
        output_path.write_bytes(
            base64.b64decode(self._image_base64(result, operation="edit", size=size, quality=quality))
        )
        return output_path

    def _raw_url_image(
        self,
        prompt: str,
        output_path: Path,
        size: str,
        quality: str,
        style_reference_path: Path | None,
    ) -> Path:
        root = (self.base_url or "https://api.openai.com/v1").rstrip("/")
        payload = {
            "model": self.model,
            "prompt": prompt,
            "n": "1",
            "size": size,
            "quality": quality,
            "response_format": "url",
        }
        if style_reference_path is None:
            response = requests.post(
                f"{root}/images/generations",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=self.timeout,
            )
            operation = "generate"
        else:
            with style_reference_path.open("rb") as image_file:
                response = requests.post(
                    f"{root}/images/edits",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    data=payload,
                    files={"image": (style_reference_path.name, image_file, _mime_type(style_reference_path))},
                    timeout=self.timeout,
                )
            operation = "edit"
        if response.status_code >= 400:
            raise GPTImageClientError(
                f"Image API returned HTTP {response.status_code}: {response.text[:2000]}",
                metadata={
                    "sdk_available": True,
                    "operation": operation,
                    "model": self.model,
                    "base_url": self.base_url or "",
                    "size": size,
                    "quality": quality,
                    "response_format": "url",
                    "status_code": response.status_code,
                },
            )
        try:
            payload_json = response.json()
        except ValueError as exc:
            raise GPTImageClientError(
                f"Image API returned non-JSON response: {response.text[:2000]}",
                metadata={"response_format": "url", "base_url": self.base_url or ""},
            ) from exc
        image_url = _image_url(payload_json)
        image_response = requests.get(image_url, timeout=self.timeout)
        if image_response.status_code >= 400:
            raise GPTImageClientError(
                f"Image URL download returned HTTP {image_response.status_code}.",
                metadata={"response_format": "url", "base_url": self.base_url or ""},
            )
        output_path.write_bytes(image_response.content)
        return output_path

    def _image_base64(self, result: Any, *, operation: str, size: str, quality: str) -> str:
        if result.data and result.data[0].b64_json:
            return result.data[0].b64_json
        raise GPTImageClientError(
            "OpenAI image generation returned no base64 image data.",
            metadata={
                "sdk_available": True,
                "operation": operation,
                "model": self.model,
                "base_url": self.base_url or "",
                "size": size,
                "quality": quality,
                "output_format": "png",
                "response_format": self.response_format,
                "response_has_data": bool(result.data),
            },
        )


def _image_url(data: dict[str, Any]) -> str:
    items = data.get("data")
    if isinstance(items, list) and items and isinstance(items[0], dict):
        url = items[0].get("url")
        if isinstance(url, str) and url:
            return url
    raise GPTImageClientError(
        f"Image API response did not contain data[0].url: {data!r}",
        metadata={"response_format": "url"},
    )


def _mime_type(path: Path) -> str:
    suffix = path.suffix.casefold()
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".webp":
        return "image/webp"
    return "image/png"
