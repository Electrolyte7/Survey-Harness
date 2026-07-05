from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from urllib.request import Request, urlopen

from src.harness.config import Settings
from src.harness.server import create_server


def test_local_server_runs_plan_and_survey(tmp_path: Path) -> None:
    settings = Settings(output_dir=tmp_path / "outputs", log_dir=tmp_path / "logs")
    server = create_server(settings=settings, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        host, port = server.server_address
        base = f"http://{host}:{port}"

        health = _read_json(f"{base}/health")
        assert health["ok"] is True

        plan = _post_json(f"{base}/api/plan", {"topic": "World Models", "mock": True})
        assert plan["ok"] is True
        assert plan["plan"]["topic"] == "World Models"

        survey = _post_json(f"{base}/api/survey", {"topic": "World Models", "mock": True})
        job_id = survey["job_id"]
        assert survey["ok"] is True

        run = _wait_for_run(f"{base}/api/runs/{job_id}")
        assert run["status"] == "completed"
        assert run["artifact_index"]

        artifacts = _read_json(f"{base}/api/runs/{job_id}/artifacts")
        assert "survey.md" in artifacts["artifacts"]

        survey_markdown = _read_text(f"{base}/api/runs/{job_id}/artifacts/survey.md")
        assert survey_markdown.startswith("# World Models")

        index_html = _read_text(f"{base}/")
        assert "Survey Harness" in index_html
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _read_json(url: str) -> dict[str, object]:
    with urlopen(url, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def _read_text(url: str) -> str:
    with urlopen(url, timeout=30) as response:
        return response.read().decode("utf-8")


def _post_json(url: str, payload: dict[str, object]) -> dict[str, object]:
    request = Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def _wait_for_run(url: str, timeout_seconds: int = 30) -> dict[str, object]:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        data = _read_json(url)
        run = data["run"]
        if run["status"] in {"completed", "failed"}:
            return run
        time.sleep(0.5)
    raise AssertionError("run did not finish in time")
