from __future__ import annotations

from argparse import Namespace

import run_pipeline


def test_should_run_judge_requires_flag_or_env(monkeypatch) -> None:
    monkeypatch.delenv("JUDGE_AUTO_EVAL", raising=False)

    assert run_pipeline._should_run_judge(Namespace(judge=False, no_judge=False)) is False
    assert run_pipeline._should_run_judge(Namespace(judge=True, no_judge=False)) is True


def test_should_run_judge_env_can_be_disabled_by_cli(monkeypatch) -> None:
    monkeypatch.setenv("JUDGE_AUTO_EVAL", "1")

    assert run_pipeline._should_run_judge(Namespace(judge=False, no_judge=False)) is True
    assert run_pipeline._should_run_judge(Namespace(judge=True, no_judge=True)) is False
