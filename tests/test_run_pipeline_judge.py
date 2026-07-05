from __future__ import annotations

import json
import sys

import run_pipeline
from src.harness import config


def _prepare_env(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setattr(config, "load_dotenv", lambda dotenv_path=None: True)
    monkeypatch.delenv("INTERN_S2_API_KEY", raising=False)
    monkeypatch.delenv("INTERN_API_KEY", raising=False)
    monkeypatch.delenv("INTERN_S2_API_KEYS", raising=False)
    monkeypatch.delenv("SCIVERSE_API_TOKEN", raising=False)
    monkeypatch.delenv("JUDGE_AUTO_EVAL", raising=False)


def _fake_judge(monkeypatch) -> None:
    import src.harness.pipeline as pipeline_module

    def fake_evaluate(*, run_dir, topic, client=None):
        return {
            "ok": True,
            "topic": topic,
            "run_dir": str(run_dir),
            "loaded_artifacts": ["plan", "draft", "evidence"],
            "judge": {
                "overall_score": 4,
                "rubric_scores": {"citation_support": 5},
                "findings": [],
                "repair_actions": [],
                "model": "fake-judge",
            },
        }

    monkeypatch.setattr(pipeline_module, "evaluate_survey_artifacts", fake_evaluate)


def test_run_pipeline_all_with_judge_writes_reports(tmp_path, monkeypatch) -> None:
    _prepare_env(tmp_path, monkeypatch)
    _fake_judge(monkeypatch)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_pipeline.py",
            "--topic",
            "World Models",
            "--stage",
            "all",
            "--offline",
            "--judge",
        ],
    )

    assert run_pipeline.main() == 0

    out = tmp_path / "out"
    assert (out / "judge_report.json").exists()
    assert (out / "judge_report.md").exists()
    payload = json.loads((out / "judge_report.json").read_text(encoding="utf-8"))
    assert payload["judge"]["model"] == "fake-judge"


def test_run_pipeline_no_judge_overrides_env(tmp_path, monkeypatch) -> None:
    _prepare_env(tmp_path, monkeypatch)
    _fake_judge(monkeypatch)
    monkeypatch.setenv("JUDGE_AUTO_EVAL", "1")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_pipeline.py",
            "--topic",
            "World Models",
            "--stage",
            "all",
            "--offline",
            "--no-judge",
        ],
    )

    assert run_pipeline.main() == 0
    assert not (tmp_path / "out" / "judge_report.json").exists()
