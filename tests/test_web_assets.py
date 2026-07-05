from __future__ import annotations

import base64
from pathlib import Path

from fastapi.testclient import TestClient

from src.harness.web.jobs import JobRecord, job_manager
from web_app import app

PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/p9sAAAAASUVORK5CYII="
)


def _register_job(tmp_path: Path, job_id: str = "assettest") -> Path:
    output_dir = tmp_path / "outputs" / "web" / job_id
    log_dir = tmp_path / "logs" / "web" / job_id
    (output_dir / "figures").mkdir(parents=True)
    (output_dir / "overview").mkdir(parents=True)
    log_dir.mkdir(parents=True)
    record = JobRecord(
        job_id=job_id,
        topic="World Models",
        mock=True,
        output_dir=output_dir,
        log_dir=log_dir,
        status="done",
    )
    with job_manager._lock:
        job_manager._jobs[job_id] = record
    return output_dir


def _remove_job(job_id: str) -> None:
    with job_manager._lock:
        job_manager._jobs.pop(job_id, None)


def test_asset_route_returns_job_figure_file(tmp_path: Path) -> None:
    job_id = "assetok"
    output_dir = _register_job(tmp_path, job_id)
    (output_dir / "figures" / "demo.png").write_bytes(PNG_BYTES)

    try:
        response = TestClient(app).get(f"/api/jobs/{job_id}/assets/figures/demo.png")
    finally:
        _remove_job(job_id)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/png")
    assert response.content == PNG_BYTES


def test_asset_route_returns_job_overview_file(tmp_path: Path) -> None:
    job_id = "assetoverview"
    output_dir = _register_job(tmp_path, job_id)
    (output_dir / "overview" / "overview.png").write_bytes(PNG_BYTES)

    try:
        response = TestClient(app).get(f"/api/jobs/{job_id}/assets/overview/overview.png")
    finally:
        _remove_job(job_id)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/png")
    assert response.content == PNG_BYTES


def test_asset_route_rejects_path_traversal(tmp_path: Path) -> None:
    job_id = "assettraverse"
    _register_job(tmp_path, job_id)

    try:
        response = TestClient(app).get(f"/api/jobs/{job_id}/assets/figures/%2e%2e/secret.png")
    finally:
        _remove_job(job_id)

    assert response.status_code in {400, 404}


def test_asset_route_rejects_missing_and_non_image_files(tmp_path: Path) -> None:
    job_id = "assetmissing"
    output_dir = _register_job(tmp_path, job_id)
    (output_dir / "figures" / "note.txt").write_text("secret", encoding="utf-8")

    try:
        client = TestClient(app)
        missing = client.get(f"/api/jobs/{job_id}/assets/figures/missing.png")
        non_image = client.get(f"/api/jobs/{job_id}/assets/figures/note.txt")
    finally:
        _remove_job(job_id)

    assert missing.status_code == 404
    assert non_image.status_code == 404


def test_asset_route_rejects_non_allowed_directory(tmp_path: Path) -> None:
    job_id = "assetdir"
    output_dir = _register_job(tmp_path, job_id)
    (output_dir / "private").mkdir()
    (output_dir / "private" / "demo.png").write_bytes(PNG_BYTES)

    try:
        response = TestClient(app).get(f"/api/jobs/{job_id}/assets/private/demo.png")
    finally:
        _remove_job(job_id)

    assert response.status_code == 404


def test_asset_route_rejects_unsafe_svg(tmp_path: Path) -> None:
    job_id = "assetsvg"
    output_dir = _register_job(tmp_path, job_id)
    (output_dir / "figures" / "bad.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" onload="alert(1)"></svg>',
        encoding="utf-8",
    )

    try:
        response = TestClient(app).get(f"/api/jobs/{job_id}/assets/figures/bad.svg")
    finally:
        _remove_job(job_id)

    assert response.status_code == 404
