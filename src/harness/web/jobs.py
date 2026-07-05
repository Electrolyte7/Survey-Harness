from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Literal
from uuid import uuid4

from src.harness.config import load_settings
from src.harness.pipeline import HarnessPipeline

STAGE_ORDER = ["plan", "read", "synthesize", "figures", "write", "verify", "polish", "overview"]
StageStatus = Literal["pending", "running", "done", "failed"]
JobStatus = Literal["queued", "running", "done", "failed"]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class JobRecord:
    job_id: str
    topic: str
    mock: bool
    output_dir: Path
    log_dir: Path
    status: JobStatus = "queued"
    current_stage: str | None = None
    error: str | None = None
    stages: dict[str, StageStatus] = field(
        default_factory=lambda: {stage: "pending" for stage in STAGE_ORDER}
    )
    created_at: str = field(default_factory=_utc_now)
    updated_at: str = field(default_factory=_utc_now)

    def snapshot(self) -> dict[str, object]:
        return {
            "job_id": self.job_id,
            "topic": self.topic,
            "mock": self.mock,
            "status": self.status,
            "current_stage": self.current_stage,
            "error": self.error,
            "stages": [
                {"name": stage, "status": self.stages[stage]}
                for stage in STAGE_ORDER
            ],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class JobManager:
    def __init__(self, max_workers: int = 2) -> None:
        self._jobs: dict[str, JobRecord] = {}
        self._lock = Lock()
        self._executor = ThreadPoolExecutor(max_workers=max_workers)

    def create_job(self, topic: str, mock: bool) -> dict[str, object]:
        job_id = self._new_job_id()
        record = JobRecord(
            job_id=job_id,
            topic=topic,
            mock=mock,
            output_dir=Path("outputs/web") / job_id,
            log_dir=Path("logs/web") / job_id,
        )
        with self._lock:
            self._jobs[job_id] = record
        self._executor.submit(self._run_job, job_id)
        return record.snapshot()

    def get_job(self, job_id: str) -> dict[str, object] | None:
        with self._lock:
            record = self._jobs.get(job_id)
            return record.snapshot() if record else None

    def get_paths(self, job_id: str) -> tuple[Path, Path] | None:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return None
            return record.output_dir, record.log_dir

    def _run_job(self, job_id: str) -> None:
        current_stage: str | None = None
        try:
            record = self._require_record(job_id)
            self._set_job_status(job_id, "running", current_stage=None, error=None)
            settings = replace(
                load_settings(),
                output_dir=record.output_dir,
                log_dir=record.log_dir,
            )
            pipeline = HarnessPipeline(force_mock=record.mock, settings=settings)
            for stage in STAGE_ORDER:
                current_stage = stage
                self._set_stage_status(job_id, stage, "running")
                try:
                    self._run_stage(pipeline, record.topic, stage)
                except Exception:
                    if stage != "overview":
                        raise
                self._set_stage_status(job_id, stage, "done")
            self._set_job_status(job_id, "done", current_stage=None, error=None)
        except Exception as exc:  # pragma: no cover - exercised by API smoke paths
            self._fail_job(job_id, current_stage, exc)

    def _run_stage(self, pipeline: HarnessPipeline, topic: str, stage: str) -> None:
        if stage == "plan":
            pipeline.run_plan(topic)
        elif stage == "read":
            pipeline.run_read(topic)
        elif stage == "synthesize":
            pipeline.run_synthesize(topic)
        elif stage == "figures":
            pipeline.run_figures(topic)
        elif stage == "write":
            pipeline.run_write(topic)
        elif stage == "verify":
            pipeline.run_verify(topic)
        elif stage == "polish":
            pipeline.run_polish(topic)
        elif stage == "overview":
            pipeline.run_overview(topic)
        else:  # pragma: no cover - guarded by STAGE_ORDER
            raise ValueError(f"Unsupported stage: {stage}")

    def _new_job_id(self) -> str:
        while True:
            job_id = uuid4().hex[:12]
            with self._lock:
                if job_id not in self._jobs:
                    return job_id

    def _require_record(self, job_id: str) -> JobRecord:
        with self._lock:
            record = self._jobs[job_id]
            return record

    def _set_job_status(
        self,
        job_id: str,
        status: JobStatus,
        *,
        current_stage: str | None,
        error: str | None,
    ) -> None:
        with self._lock:
            record = self._jobs[job_id]
            record.status = status
            record.current_stage = current_stage
            record.error = error
            record.updated_at = _utc_now()

    def _set_stage_status(self, job_id: str, stage: str, status: StageStatus) -> None:
        with self._lock:
            record = self._jobs[job_id]
            record.status = "running"
            record.current_stage = stage if status == "running" else record.current_stage
            record.stages[stage] = status
            record.updated_at = _utc_now()

    def _fail_job(self, job_id: str, stage: str | None, exc: Exception) -> None:
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return
            record.status = "failed"
            record.current_stage = stage
            record.error = str(exc) or exc.__class__.__name__
            if stage in record.stages:
                record.stages[stage] = "failed"
            record.updated_at = _utc_now()


job_manager = JobManager()
