from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from src.harness.config import Settings
from src.harness.web import server


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        intern_api_base="b",
        intern_api_endpoint="/e",
        intern_api_key=None,
        intern_model="m",
        intern_timeout=1,
        intern_thinking_mode=False,
        intern_max_retries=1,
        output_dir=tmp_path / "out",
        log_dir=tmp_path / "logs",
    )


class _Logger:
    def __init__(self) -> None:
        self.warnings: list[str] = []

    def warning(self, message: str, *args) -> None:
        self.warnings.append(message % args if args else message)


class _FakePipeline:
    calls: list[str] = []
    render_overview = object()
    fail_overview = False
    fail_figures = False

    def __init__(self, *, offline: bool, settings: Settings) -> None:
        self.logger = _Logger()

    def run_plan(self, topic: str):
        self.calls.append("plan")
        return SimpleNamespace(topic=topic)

    def run_discover(self, topic: str, *, plan):
        self.calls.append("discover")
        return SimpleNamespace(topic=topic, papers=[SimpleNamespace(paper_id="p1")])

    def run_cards(self, topic: str, *, discovery):
        self.calls.append("cards")
        return SimpleNamespace(topic=topic, cards=[SimpleNamespace(paper_id="p1")]), []

    def run_taxonomy(self, topic: str, *, cards):
        self.calls.append("taxonomy")
        return SimpleNamespace(topic=topic, roots=[])

    def run_figures(self, topic: str, *, discovery, cards, taxonomy):
        self.calls.append("figures")
        if self.fail_figures:
            raise RuntimeError("figures unavailable")
        return SimpleNamespace(
            topic=topic,
            figures=[SimpleNamespace(selected=True)],
        )

    def run_overview(self, topic: str, *, taxonomy, cards):
        self.calls.append("overview")
        if self.fail_overview:
            raise RuntimeError("overview unavailable")
        return SimpleNamespace(
            image_path="overview/overview.svg",
            source="mock",
            reason="",
        )

    def run_write(self, topic: str, *, plan, evidences, inject_false_claim):
        self.calls.append("write")
        return SimpleNamespace(topic=topic)

    def run_verify(self, topic: str, *, draft, evidences):
        self.calls.append("verify")
        return SimpleNamespace(summary={"supported": 1})

    def run_render(self, topic: str, **kwargs):
        self.calls.append("render")
        type(self).render_overview = kwargs.get("overview")
        return {"html": str(Path("report.html"))}


def _seed_run(run_id: str) -> None:
    with server._LOCK:
        server._RUNS.clear()
        server._RUNS[run_id] = {
            "stage": "plan",
            "done": False,
            "details": {},
            "start": 0.0,
            "topic": "World Models",
        }


def test_web_pipeline_runs_overview_before_render(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(server, "load_settings", lambda: _settings(tmp_path))
    monkeypatch.setattr(server, "HarnessPipeline", _FakePipeline)
    _FakePipeline.calls = []
    _FakePipeline.fail_overview = False
    _FakePipeline.fail_figures = False
    run_id = "callorder"
    _seed_run(run_id)

    server._run_pipeline(run_id, {"topic": "World Models", "offline": True})

    assert _FakePipeline.calls == [
        "plan",
        "discover",
        "cards",
        "taxonomy",
        "figures",
        "overview",
        "write",
        "verify",
        "render",
    ]
    assert _FakePipeline.render_overview is not None
    assert server._RUNS[run_id]["done"] is True
    assert server._RUNS[run_id]["details"]["figures"] == "1 selected / 1 extracted"
    assert server._RUNS[run_id]["details"]["overview"] == "mock -> overview/overview.svg"


def test_web_pipeline_overview_failure_is_non_blocking(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(server, "load_settings", lambda: _settings(tmp_path))
    monkeypatch.setattr(server, "HarnessPipeline", _FakePipeline)
    _FakePipeline.calls = []
    _FakePipeline.fail_overview = True
    _FakePipeline.fail_figures = False
    run_id = "overviewfail"
    _seed_run(run_id)

    server._run_pipeline(run_id, {"topic": "World Models", "offline": True})

    assert _FakePipeline.calls == [
        "plan",
        "discover",
        "cards",
        "taxonomy",
        "figures",
        "overview",
        "write",
        "verify",
        "render",
    ]
    assert _FakePipeline.render_overview is None
    assert server._RUNS[run_id]["stage"] == "done"
    assert "error" not in server._RUNS[run_id]
    assert server._RUNS[run_id]["details"]["overview"] == "failed: overview unavailable"


def test_web_pipeline_figures_failure_is_non_blocking(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(server, "load_settings", lambda: _settings(tmp_path))
    monkeypatch.setattr(server, "HarnessPipeline", _FakePipeline)
    _FakePipeline.calls = []
    _FakePipeline.fail_overview = False
    _FakePipeline.fail_figures = True
    run_id = "figuresfail"
    _seed_run(run_id)

    server._run_pipeline(run_id, {"topic": "World Models", "offline": True})

    assert _FakePipeline.calls == [
        "plan",
        "discover",
        "cards",
        "taxonomy",
        "figures",
        "overview",
        "write",
        "verify",
        "render",
    ]
    assert server._RUNS[run_id]["stage"] == "done"
    assert server._RUNS[run_id]["details"]["figures"] == "failed: figures unavailable"


def test_web_offline_pipeline_embeds_mock_overview_svg(monkeypatch, tmp_path: Path) -> None:
    from src.harness import config

    monkeypatch.setattr(server, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(config, "load_dotenv", lambda dotenv_path=None: True)
    for key in [
        "INTERN_S2_API_KEY",
        "INTERN_API_KEY",
        "INTERN_S2_API_KEYS",
        "SCIVERSE_API_TOKEN",
        "OPENAI_API_KEY",
    ]:
        monkeypatch.delenv(key, raising=False)

    run_id = "offlineoverview"
    _seed_run(run_id)

    server._run_pipeline(run_id, {"topic": "World Models", "offline": True})

    state = server._RUNS[run_id]
    assert state["stage"] == "done"
    html = Path(state["report_path"]).read_text(encoding="utf-8")
    assert "figure class='overview'" in html
    assert "data:image/svg+xml;base64," in html
