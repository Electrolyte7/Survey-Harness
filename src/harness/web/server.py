"""Minimal stdlib HTTP server for the interactive survey UI (no extra deps).

Serves the single-page frontend and runs the pipeline stage-by-stage in a
background thread, exposing progress for the UI to poll. Each run writes to its
own output dir so concurrent runs don't clobber each other.
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from ..config import load_settings
from ..pipeline import HarnessPipeline

WEB_DIR = Path(__file__).resolve().parent
INDEX = WEB_DIR / "index.html"
REPO_ROOT = WEB_DIR.parents[2]

_RUNS: dict[str, dict] = {}
_LOCK = threading.Lock()

_MODELS = {"intern-s2-preview", "intern-s1-pro", "intern-s1", "intern-s1-mini"}


def _update(run_id: str, **kw) -> None:
    with _LOCK:
        _RUNS[run_id].update(kw)


def _detail(run_id: str, key: str, value: str) -> None:
    with _LOCK:
        _RUNS[run_id]["details"][key] = value


def _run_pipeline(run_id: str, payload: dict) -> None:
    start = _RUNS[run_id]["start"]
    try:
        topic = (payload.get("topic") or "World Models").strip()
        offline = bool(payload.get("offline"))
        source = payload.get("source") or "both"
        model = payload.get("model") or "intern-s2-preview"
        if model not in _MODELS:
            model = "intern-s2-preview"
        inject = bool(payload.get("inject_false_claim"))

        out = REPO_ROOT / "outputs" / "web" / run_id
        settings = replace(
            load_settings(), survey_source=source, intern_model=model,
            output_dir=out, log_dir=out / "logs",
        )
        pipeline = HarnessPipeline(offline=offline, settings=settings)

        _update(run_id, stage="plan")
        plan = pipeline.run_plan(topic)

        _update(run_id, stage="discover")
        discovery = pipeline.run_discover(topic, plan=plan)
        _detail(run_id, "discover", f"{len(discovery.papers)} papers kept")

        _update(run_id, stage="cards")
        cards, evidences = pipeline.run_cards(topic, discovery=discovery)
        _detail(run_id, "cards", f"{len(cards.cards)} cards · {len(evidences)} evidence rows")

        _update(run_id, stage="taxonomy")
        taxonomy = pipeline.run_taxonomy(topic, cards=cards)

        figures = None
        _update(run_id, stage="figures")
        try:
            figures = pipeline.run_figures(topic, discovery=discovery, cards=cards, taxonomy=taxonomy)
        except Exception as exc:
            pipeline.logger.warning("Figures stage failed in web run; continuing: %s", exc)
            _detail(run_id, "figures", f"failed: {exc}")
        else:
            selected = sum(1 for figure in figures.figures if figure.selected)
            _detail(run_id, "figures", f"{selected} selected / {len(figures.figures)} extracted")

        overview = None
        _update(run_id, stage="overview")
        try:
            overview = pipeline.run_overview(topic, taxonomy=taxonomy, cards=cards)
        except Exception as exc:
            pipeline.logger.warning("Overview stage failed in web run; continuing: %s", exc)
            _detail(run_id, "overview", f"failed: {exc}")
        else:
            if overview.image_path:
                _detail(run_id, "overview", f"{overview.source} -> {overview.image_path}")
            else:
                reason = overview.reason or "no image produced"
                _detail(run_id, "overview", f"{overview.source}: {reason}")

        _update(run_id, stage="write")
        draft = pipeline.run_write(topic, plan=plan, evidences=evidences, inject_false_claim=inject)

        _update(run_id, stage="verify")
        verified = pipeline.run_verify(topic, draft=draft, evidences=evidences)
        _detail(run_id, "verify", _fmt_summary(verified.summary))

        _update(run_id, stage="render")
        paths = pipeline.run_render(
            topic, discovery=discovery, cards=cards, taxonomy=taxonomy,
            verified=verified, evidences=evidences, figures=figures, overview=overview,
        )

        _update(
            run_id, stage="done", done=True, report_path=paths["html"],
            summary=verified.summary, papers=len(discovery.papers), elapsed=time.time() - start,
        )
    except Exception as exc:  # never let the worker die silently
        _update(run_id, stage="error", done=True, error=str(exc), elapsed=time.time() - start)


def _fmt_summary(summary: dict) -> str:
    order = ["supported", "partially_supported", "overclaim", "unsupported", "uncited"]
    parts = [f"{summary[k]} {k.split('_')[0]}" for k in order if summary.get(k)]
    return " · ".join(parts) or "no claims"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # keep the console quiet
        pass

    def _send(self, code: int, body, ctype: str = "application/json") -> None:
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        route = urlparse(self.path)
        if route.path in ("/", "/index.html"):
            self._send(200, INDEX.read_text(encoding="utf-8"), "text/html; charset=utf-8")
            return
        if route.path == "/api/status":
            run_id = parse_qs(route.query).get("id", [""])[0]
            with _LOCK:
                state = dict(_RUNS.get(run_id, {}))
            if not state:
                self._send(404, json.dumps({"error": "unknown run"}))
                return
            state.setdefault("elapsed", time.time() - state.get("start", time.time()))
            state.pop("start", None)
            state.pop("report_path", None)
            self._send(200, json.dumps(state))
            return
        if route.path == "/api/report":
            run_id = parse_qs(route.query).get("id", [""])[0]
            with _LOCK:
                report_path = _RUNS.get(run_id, {}).get("report_path")
            if report_path and Path(report_path).exists():
                self._send(200, Path(report_path).read_bytes(), "text/html; charset=utf-8")
                return
            self._send(404, "Report not ready.", "text/plain; charset=utf-8")
            return
        self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self) -> None:
        route = urlparse(self.path)
        if route.path == "/api/run":
            length = int(self.headers.get("Content-Length", 0) or 0)
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                self._send(400, json.dumps({"error": "bad JSON"}))
                return
            run_id = uuid.uuid4().hex[:12]
            with _LOCK:
                _RUNS[run_id] = {
                    "stage": "plan", "done": False, "details": {},
                    "start": time.time(), "topic": payload.get("topic"),
                }
            threading.Thread(target=_run_pipeline, args=(run_id, payload), daemon=True).start()
            self._send(200, json.dumps({"run_id": run_id}))
            return
        self._send(404, json.dumps({"error": "not found"}))


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Evidence-Grounded Survey Harness UI  →  http://{host}:{port}/")
    print("Ctrl-C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
        server.shutdown()
