from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import requests

from ..types import ToolSpec


class MinerUClient:
    def __init__(
        self,
        base_url: str | None = None,
        token: str | None = None,
        poll_timeout: int = 300,
        poll_interval: int = 3,
        session: Any | None = None,
    ) -> None:
        self.base_url = (base_url or os.getenv("MINERU_API_BASE_URL") or "https://mineru.net").rstrip("/")
        self.token = token or os.getenv("MINERU_API_KEY")
        self.poll_timeout = poll_timeout
        self.poll_interval = poll_interval
        self.session = session or requests.Session()

    def parse_url(self, arguments: dict[str, Any]) -> dict[str, Any]:
        mode = arguments.get("mode") or os.getenv("MINERU_DEFAULT_MODE", "agent")
        if mode != "agent":
            return self._precise_parse_url(arguments)

        payload = _clean_payload(
            arguments,
            allowed={
                "url",
                "file_name",
                "language",
                "enable_table",
                "is_ocr",
                "enable_formula",
                "page_range",
            },
        )
        response = self.session.post(f"{self.base_url}/api/v1/agent/parse/url", json=payload)
        submitted = _json_or_error(response, "MinerU submit")
        if not submitted.get("ok", True):
            return submitted
        task_id = submitted.get("data", {}).get("task_id")
        result = {"ok": True, "mode": "agent", "task_id": task_id, **submitted}
        if arguments.get("poll", True) and task_id:
            return self.get_result({"task_id": task_id, "mode": "agent", "download": True})
        return result

    def parse_file(self, arguments: dict[str, Any]) -> dict[str, Any]:
        file_path = Path(arguments["file_path"]).expanduser().resolve()
        payload = _clean_payload(
            arguments,
            allowed={"language", "enable_table", "is_ocr", "enable_formula", "page_range"},
        )
        payload["file_name"] = file_path.name
        response = self.session.post(f"{self.base_url}/api/v1/agent/parse/file", json=payload)
        submitted = _json_or_error(response, "MinerU file submit")
        if not submitted.get("ok", True):
            return submitted
        data = submitted.get("data", {})
        file_url = data.get("file_url")
        task_id = data.get("task_id")
        if not file_url:
            return {"ok": False, "error_type": "MalformedResponse", "message": "Missing file_url", "retryable": False}
        with file_path.open("rb") as handle:
            put_response = self.session.put(file_url, data=handle)
        if put_response.status_code not in {200, 201}:
            return {
                "ok": False,
                "error_type": "UploadError",
                "message": f"MinerU signed upload failed with HTTP {put_response.status_code}",
                "retryable": False,
            }
        if arguments.get("poll", True) and task_id:
            return self.get_result({"task_id": task_id, "mode": "agent", "download": True})
        return {"ok": True, "mode": "agent", "task_id": task_id, "state": "waiting-file"}

    def get_result(self, arguments: dict[str, Any]) -> dict[str, Any]:
        mode = arguments.get("mode") or "agent"
        if mode != "agent":
            return self._precise_get_result(arguments)
        task_id = arguments["task_id"]
        timeout = int(arguments.get("timeout_seconds") or self.poll_timeout)
        start = time.monotonic()
        while True:
            response = self.session.get(f"{self.base_url}/api/v1/agent/parse/{task_id}")
            result = _json_or_error(response, "MinerU result")
            if not result.get("ok", True):
                return result
            data = result.get("data", {})
            state = data.get("state")
            if state == "done":
                output = {"ok": True, "mode": "agent", **data}
                markdown_url = data.get("markdown_url")
                if arguments.get("download", True) and markdown_url:
                    markdown_response = self.session.get(markdown_url)
                    output["markdown"] = markdown_response.text
                return output
            if state == "failed":
                return {
                    "ok": False,
                    "error_type": "ParseFailed",
                    "message": data.get("err_msg", "MinerU parse failed."),
                    "err_code": data.get("err_code"),
                    "retryable": False,
                }
            if time.monotonic() - start >= timeout:
                return {
                    "ok": False,
                    "error_type": "Timeout",
                    "message": f"MinerU task did not finish within {timeout}s: {task_id}",
                    "retryable": True,
                    "task_id": task_id,
                }
            time.sleep(self.poll_interval)

    def _precise_parse_url(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if not self.token:
            return {"ok": False, "error_type": "AuthError", "message": "MINERU_API_KEY is not configured.", "retryable": False}
        payload = _clean_payload(
            arguments,
            allowed={
                "url",
                "is_ocr",
                "enable_formula",
                "enable_table",
                "language",
                "data_id",
                "callback",
                "seed",
                "extra_formats",
                "page_ranges",
                "model_version",
                "no_cache",
                "cache_tolerance",
            },
        )
        response = self.session.post(
            f"{self.base_url}/api/v4/extract/task",
            headers={"Authorization": f"Bearer {self.token}"},
            json=payload,
        )
        return _json_or_error(response, "MinerU precise submit")

    def _precise_get_result(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if not self.token:
            return {"ok": False, "error_type": "AuthError", "message": "MINERU_API_KEY is not configured.", "retryable": False}
        task_id = arguments["task_id"]
        response = self.session.get(
            f"{self.base_url}/api/v4/extract/task/{task_id}",
            headers={"Authorization": f"Bearer {self.token}"},
        )
        return _json_or_error(response, "MinerU precise result")


def build_mineru_tools(client: MinerUClient | None = None) -> list[ToolSpec]:
    client = client or MinerUClient()
    return [
        ToolSpec(
            name="mineru_parse_url",
            description="Submit a document URL to MinerU and optionally poll for Markdown result.",
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "file_name": {"type": "string"},
                    "language": {"type": "string"},
                    "page_range": {"type": "string"},
                    "enable_table": {"type": "boolean"},
                    "is_ocr": {"type": "boolean"},
                    "enable_formula": {"type": "boolean"},
                    "mode": {"type": "string", "enum": ["agent", "precise"]},
                    "poll": {"type": "boolean"},
                },
                "required": ["url"],
            },
            handler=client.parse_url,
            group="document_parse",
            stage_tags=("parse", "extract"),
        ),
        ToolSpec(
            name="mineru_parse_file",
            description="Upload a local file through MinerU signed upload and optionally poll result.",
            parameters={
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "language": {"type": "string"},
                    "page_range": {"type": "string"},
                    "enable_table": {"type": "boolean"},
                    "is_ocr": {"type": "boolean"},
                    "enable_formula": {"type": "boolean"},
                    "poll": {"type": "boolean"},
                },
                "required": ["file_path"],
            },
            handler=client.parse_file,
            group="document_parse",
            stage_tags=("parse", "extract"),
        ),
        ToolSpec(
            name="mineru_get_result",
            description="Poll a MinerU task result by task_id.",
            parameters={
                "type": "object",
                "properties": {
                    "task_id": {"type": "string"},
                    "mode": {"type": "string", "enum": ["agent", "precise"]},
                    "download": {"type": "boolean"},
                },
                "required": ["task_id"],
            },
            handler=client.get_result,
            group="document_parse",
            stage_tags=("parse", "extract"),
        ),
    ]


def _clean_payload(arguments: dict[str, Any], allowed: set[str]) -> dict[str, Any]:
    return {key: value for key, value in arguments.items() if key in allowed and value is not None}


def _json_or_error(response: Any, label: str) -> dict[str, Any]:
    if response.status_code >= 400:
        return {
            "ok": False,
            "error_type": "HTTPError",
            "message": f"{label} HTTP {response.status_code}: {response.text}",
            "retryable": response.status_code in {429, 502, 503},
        }
    data = response.json()
    if isinstance(data, dict) and data.get("code", 0) != 0:
        return {
            "ok": False,
            "error_type": "APIError",
            "message": data.get("msg", f"{label} failed"),
            "code": data.get("code"),
            "retryable": data.get("code") in {-10001, -60007, -60009},
        }
    if isinstance(data, dict):
        return {"ok": True, **data}
    return {"ok": True, "data": data}
