from __future__ import annotations

import time
from pathlib import Path

from src.harness.web import server


def test_web_worker_runs_latest_pipeline_stages(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(server, "REPO_ROOT", tmp_path)
    run_id = "testrun"
    server._RUNS.clear()
    server._RUNS[run_id] = {
        "stage": "plan",
        "done": False,
        "details": {},
        "start": time.time(),
        "topic": "World Models",
    }

    server._run_pipeline(
        run_id,
        {
            "topic": "World Models",
            "offline": True,
            "source": "both",
            "model": "intern-s2-preview",
            "inject_false_claim": True,
            "judge": False,
        },
    )

    state = server._RUNS[run_id]
    out = tmp_path / "outputs" / "web" / run_id

    assert state["stage"] == "done"
    assert state["done"] is True
    assert state["papers"] > 0
    assert "figures" in state["details"]
    assert "citation-audit" in state["details"]
    assert "overview" in state["details"]
    for name in [
        "figures.json",
        "citation_audit.json",
        "references.json",
        "references.bib",
        "references.csl.json",
        "overview_image.json",
        "report.html",
        "report.md",
    ]:
        assert (out / name).exists()

    report = (out / "report.md").read_text(encoding="utf-8")
    assert "Representative Figures" in report
    assert "Visual Overview" in report


def test_web_index_matches_latest_stage_contract() -> None:
    html = server.INDEX.read_text(encoding="utf-8")

    for stage in ["figures", "citation-audit", "overview", "judge"]:
        assert stage in html
    assert 'id="judge"' in html
