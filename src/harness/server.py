from __future__ import annotations

import argparse
import json
import mimetypes
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from .config import Settings, load_settings
from .pipeline import HarnessPipeline


@dataclass(slots=True)
class RunRecord:
    job_id: str
    topic: str
    stage: str = "survey"
    status: str = "queued"
    created_at: str = ""
    updated_at: str = ""
    output_dir: str = ""
    pipeline_run_id: str = ""
    artifact_index: dict[str, str] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    options: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["has_artifacts"] = bool(self.output_dir)
        return payload


class SurveyHarnessServerState:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._runs: dict[str, RunRecord] = {}
        self._executor = ThreadPoolExecutor(max_workers=2)
        self.static_root = Path(__file__).resolve().parents[2] / "web"

    def list_runs(self) -> list[dict[str, Any]]:
        records = {job_id: record for job_id, record in self._load_disk_runs().items()}
        with self._lock:
            records.update(self._runs)
        return [record.to_dict() for record in sorted(records.values(), key=lambda item: item.updated_at, reverse=True)]

    def get_run(self, job_id: str) -> RunRecord | None:
        with self._lock:
            record = self._runs.get(job_id)
        if record is not None:
            return record
        return self._load_disk_runs().get(job_id)

    def run_plan(self, topic: str, *, mock: bool | None = None, memory: bool | None = None, review: bool | None = None) -> dict[str, Any]:
        pipeline = self._build_pipeline(mock=mock, memory=memory, review=review, figures=False)
        plan = pipeline.run_plan(topic)
        return {
            "ok": True,
            "plan": plan.model_dump(),
        }

    def start_survey(self, topic: str, *, mock: bool | None = None, memory: bool | None = None, review: bool | None = None, figure: bool | None = None) -> RunRecord:
        job_id = self._build_job_id(topic)
        now = self._now()
        record = RunRecord(
            job_id=job_id,
            topic=topic,
            stage="survey",
            status="queued",
            created_at=now,
            updated_at=now,
            options={
                "mock": mock,
                "memory": memory,
                "review": review,
                "figure": figure,
            },
        )
        with self._lock:
            self._runs[job_id] = record
        self._executor.submit(self._run_survey_job, job_id, topic, mock, memory, review, figure)
        return record

    def artifact_names(self, job_id: str) -> list[str]:
        record = self.get_run(job_id)
        if record is None:
            return []
        if record.artifact_index:
            return sorted(set(record.artifact_index.values()))
        output_dir = self._output_dir(record)
        if output_dir is None or not output_dir.exists():
            return []
        return sorted(path.name for path in output_dir.iterdir() if path.is_file())

    def artifact_path(self, job_id: str, artifact_name: str) -> Path | None:
        record = self.get_run(job_id)
        if record is None:
            return None
        output_dir = self._output_dir(record)
        if output_dir is None or not output_dir.exists():
            return None
        candidate = record.artifact_index.get(artifact_name)
        if candidate:
            path = output_dir / candidate
            if path.exists():
                return path
        path = output_dir / artifact_name
        if path.exists():
            return path
        for stored_name, relative in record.artifact_index.items():
            if stored_name == artifact_name:
                path = output_dir / relative
                if path.exists():
                    return path
        return None

    def render_index(self) -> bytes:
        index_path = self.static_root / "index.html"
        return index_path.read_bytes()

    def _run_survey_job(
        self,
        job_id: str,
        topic: str,
        mock: bool | None,
        memory: bool | None,
        review: bool | None,
        figure: bool | None,
    ) -> None:
        self._update_run(job_id, status="running")
        try:
            pipeline = self._build_pipeline(mock=mock, memory=memory, review=review, figures=figure)
            result = pipeline.run_survey(topic, include_research_figure=figure, include_review_loop=review)
            self._update_run(
                job_id,
                status="completed",
                output_dir=result.run_manifest.output_dir,
                pipeline_run_id=result.run_manifest.run_id,
                artifact_index=result.artifact_index,
                summary={
                    "format_version": result.draft.format_version,
                    "word_count": result.draft.word_count,
                    "bibliography_count": result.draft.bibliography_count,
                    "section_titles": result.draft.section_titles,
                    "audit_summary": result.draft.audit_summary,
                    "markdown": result.draft.markdown,
                },
            )
        except Exception as exc:  # pragma: no cover - exercised via API smoke
            self._update_run(job_id, status="failed", error=str(exc))

    def _build_pipeline(
        self,
        *,
        mock: bool | None,
        memory: bool | None,
        review: bool | None,
        figures: bool | None,
    ) -> HarnessPipeline:
        settings = self.settings
        overrides: dict[str, Any] = {}
        if mock is not None:
            overrides["allow_mock_fallback"] = settings.allow_mock_fallback or mock
        if memory is not None:
            overrides["enable_memory"] = memory
        if review is not None:
            overrides["enable_review_loop"] = review
        if figures is not None:
            overrides["enable_research_figures"] = figures
        settings = replace(settings, **overrides)
        return HarnessPipeline(force_mock=bool(mock), settings=settings)

    def _update_run(self, job_id: str, **changes: Any) -> None:
        with self._lock:
            record = self._runs.get(job_id)
            if record is None:
                return
            for key, value in changes.items():
                setattr(record, key, value)
            record.updated_at = self._now()

    def _load_disk_runs(self) -> dict[str, RunRecord]:
        records: dict[str, RunRecord] = {}
        output_dir = Path(self.settings.output_dir)
        if not output_dir.exists():
            return records
        for path in output_dir.iterdir():
            if not path.is_dir():
                continue
            manifest = path / "run_manifest.json"
            if not manifest.exists():
                continue
            try:
                data = json.loads(manifest.read_text(encoding="utf-8"))
            except Exception:
                continue
            run_id = str(data.get("run_id") or path.name)
            record = RunRecord(
                job_id=run_id,
                topic=str(data.get("topic") or ""),
                stage=str(data.get("active_stage") or "survey"),
                status="completed",
                created_at=str(data.get("created_at") or ""),
                updated_at=str(data.get("created_at") or ""),
                output_dir=str(data.get("output_dir") or path),
                pipeline_run_id=run_id,
                artifact_index=dict(data.get("artifact_index") or {}),
                summary={
                    "format_version": data.get("format_version", ""),
                    "bibliography_style": data.get("bibliography_style", ""),
                    "markdown": self._read_text_file(path / "survey.md"),
                },
                options={
                    "memory": data.get("memory_enabled", False),
                    "review": data.get("review_enabled", False),
                },
            )
            records[run_id] = record
        return records

    @staticmethod
    def _read_text_file(path: Path) -> str:
        if not path.exists():
            return ""
        try:
            return path.read_text(encoding="utf-8")
        except Exception:
            return ""

    def _output_dir(self, record: RunRecord) -> Path | None:
        if not record.output_dir:
            return None
        return Path(record.output_dir)

    @staticmethod
    def _build_job_id(topic: str) -> str:
        slug = "-".join(token for token in topic.lower().split() if token)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        return f"{slug[:32] or 'survey'}-{stamp}"

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()


class SurveyHarnessHTTPRequestHandler(BaseHTTPRequestHandler):
    server_version = "SurveyHarness/0.1"

    @property
    def app(self) -> SurveyHarnessServerState:
        return self.server.app_state  # type: ignore[attr-defined]

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        parsed = urlparse(self.path)
        if parsed.path in {"/", "/index.html"}:
            self._serve_index()
            return
        if parsed.path == "/health" or parsed.path == "/api/health":
            self._json({"ok": True, "service": "survey-harness"})
            return
        if parsed.path == "/api/runs":
            self._json({"ok": True, "runs": self.app.list_runs()})
            return
        if parsed.path.startswith("/api/runs/"):
            self._handle_run_get(parsed.path)
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        parsed = urlparse(self.path)
        payload = self._read_json_body()
        if parsed.path == "/api/plan":
            topic = str(payload.get("topic") or "World Models")
            result = self.app.run_plan(
                topic,
                mock=self._maybe_bool(payload.get("mock")),
                memory=self._maybe_bool(payload.get("memory")),
                review=self._maybe_bool(payload.get("review")),
            )
            self._json(result)
            return
        if parsed.path == "/api/survey":
            topic = str(payload.get("topic") or "World Models")
            record = self.app.start_survey(
                topic,
                mock=self._maybe_bool(payload.get("mock")),
                memory=self._maybe_bool(payload.get("memory")),
                review=self._maybe_bool(payload.get("review")),
                figure=self._maybe_bool(payload.get("figure")),
            )
            self._json({"ok": True, "job_id": record.job_id, "run": record.to_dict()}, status=HTTPStatus.ACCEPTED)
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def _handle_run_get(self, path: str) -> None:
        parts = [part for part in path.split("/") if part]
        if len(parts) == 3:
            job_id = unquote(parts[-1])
            record = self.app.get_run(job_id)
            if record is None:
                self.send_error(HTTPStatus.NOT_FOUND, "Run not found")
                return
            self._json({"ok": True, "run": record.to_dict()})
            return
        if len(parts) == 4 and parts[-1] == "artifacts":
            job_id = unquote(parts[-2])
            record = self.app.get_run(job_id)
            if record is None:
                self.send_error(HTTPStatus.NOT_FOUND, "Run not found")
                return
            self._json({"ok": True, "artifacts": self.app.artifact_names(job_id)})
            return
        if len(parts) >= 5 and parts[-2] == "artifacts":
            job_id = unquote(parts[-3])
            artifact_name = unquote(parts[-1])
            path = self.app.artifact_path(job_id, artifact_name)
            if path is None or not path.exists():
                self.send_error(HTTPStatus.NOT_FOUND, "Artifact not found")
                return
            self._serve_file(path)
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def _serve_index(self) -> None:
        index_path = self.app.static_root / "index.html"
        if not index_path.exists():
            self.send_error(HTTPStatus.NOT_FOUND, "UI not found")
            return
        self._serve_file(index_path)

    def _serve_file(self, path: Path) -> None:
        data = path.read_bytes()
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if path.suffix == ".md":
            content_type = "text/markdown; charset=utf-8"
        elif path.suffix in {".json", ".map"}:
            content_type = "application/json; charset=utf-8"
        elif path.suffix in {".html", ".htm"}:
            content_type = "text/html; charset=utf-8"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        if not raw:
            return {}
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception:
            return {}
        return payload if isinstance(payload, dict) else {}

    @staticmethod
    def _maybe_bool(value: Any) -> bool | None:
        if value is None:
            return None
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"1", "true", "yes", "on"}:
                return True
            if lowered in {"0", "false", "no", "off"}:
                return False
        return None

    def log_message(self, format: str, *args: Any) -> None:  # pragma: no cover - quiet server logs in tests
        return


class SurveyHarnessHTTPServer(ThreadingHTTPServer):
    def __init__(self, server_address: tuple[str, int], RequestHandlerClass, app_state: SurveyHarnessServerState) -> None:
        super().__init__(server_address, RequestHandlerClass)
        self.app_state = app_state


def create_server(settings: Settings | None = None, host: str = "127.0.0.1", port: int = 8000) -> SurveyHarnessHTTPServer:
    app_state = SurveyHarnessServerState(settings or load_settings())
    return SurveyHarnessHTTPServer((host, port), SurveyHarnessHTTPRequestHandler, app_state)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Survey-Harness local server.")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind the server to.")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind the server to.")
    args = parser.parse_args()

    server = create_server(host=args.host, port=args.port)
    print(f"Survey-Harness server listening on http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
