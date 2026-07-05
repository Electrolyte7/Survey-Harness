from __future__ import annotations

from pathlib import Path

from src.harness.web import jobs
from src.harness.web.jobs import JobManager, JobRecord


class FakePipeline:
    def __init__(self, *args, **kwargs) -> None:
        pass

    def run_plan(self, topic: str) -> None:
        pass

    def run_read(self, topic: str) -> None:
        pass

    def run_synthesize(self, topic: str) -> None:
        pass

    def run_figures(self, topic: str) -> None:
        pass

    def run_write(self, topic: str) -> None:
        pass

    def run_verify(self, topic: str) -> None:
        pass

    def run_polish(self, topic: str) -> None:
        pass

    def run_overview(self, topic: str) -> None:
        raise RuntimeError("optional overview failed")


def test_web_job_does_not_fail_when_optional_overview_raises(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(jobs, "HarnessPipeline", FakePipeline)
    manager = JobManager(max_workers=1)
    job_id = "overviewfail"
    record = JobRecord(
        job_id=job_id,
        topic="World Models",
        mock=True,
        output_dir=tmp_path / "outputs",
        log_dir=tmp_path / "logs",
    )
    with manager._lock:
        manager._jobs[job_id] = record

    manager._run_job(job_id)
    snapshot = manager.get_job(job_id)

    assert snapshot is not None
    assert snapshot["status"] == "done"
    assert snapshot["error"] is None
    stages = {stage["name"]: stage["status"] for stage in snapshot["stages"]}
    assert stages["overview"] == "done"
