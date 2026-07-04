from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from src.harness.web.assets import media_type_for_path, resolve_figure_asset
from src.harness.web.jobs import job_manager
from src.harness.web.render import render_html_document, render_survey_html

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "src" / "harness" / "web"
STATIC_DIR = WEB_DIR / "static"
TEMPLATE_DIR = WEB_DIR / "templates"

app = FastAPI(title="Survey Harness Web UI")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATE_DIR))


class JobCreateRequest(BaseModel):
    topic: str
    mock: bool = False


@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    return _template_response(request)


@app.post("/api/jobs")
def create_job(payload: JobCreateRequest) -> dict[str, str]:
    topic = payload.topic.strip()
    if not topic:
        raise HTTPException(status_code=400, detail="Topic must not be empty.")
    if len(topic) > 200:
        raise HTTPException(status_code=400, detail="Topic must be 200 characters or fewer.")
    job = job_manager.create_job(topic=topic, mock=payload.mock)
    return {"job_id": str(job["job_id"])}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, object]:
    job = job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


@app.get("/api/jobs/{job_id}/result")
def get_result(job_id: str) -> dict[str, str]:
    job, output_dir = _require_completed_job(job_id)
    markdown_text, papers_payload = _load_result_artifacts(output_dir)
    html = render_survey_html(
        markdown_text,
        papers_payload,
        asset_base_url=f"/api/jobs/{job_id}/assets/",
    )
    return {
        "html": html,
        "topic": str(job["topic"]),
        "markdown_download_url": f"/api/jobs/{job_id}/download/md",
        "pdf_download_url": f"/api/jobs/{job_id}/download/pdf",
    }


@app.get("/api/jobs/{job_id}/download/md")
def download_markdown(job_id: str) -> FileResponse:
    _, output_dir = _require_completed_job(job_id)
    markdown_path = output_dir / "final_survey.md"
    if not markdown_path.exists():
        raise HTTPException(status_code=404, detail="Markdown result not found.")
    return FileResponse(
        markdown_path,
        media_type="text/markdown; charset=utf-8",
        filename=f"survey_{job_id}.md",
    )


@app.get("/api/jobs/{job_id}/assets/{asset_path:path}")
def get_job_asset(job_id: str, asset_path: str) -> FileResponse:
    paths = job_manager.get_paths(job_id)
    if paths is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    output_dir, _ = paths
    try:
        asset = resolve_figure_asset(output_dir, asset_path)
    except (FileNotFoundError, ValueError):
        raise HTTPException(status_code=404, detail="Asset not found.") from None
    return FileResponse(asset, media_type=media_type_for_path(asset))


@app.get("/api/jobs/{job_id}/download/pdf")
def download_pdf(job_id: str) -> Response:
    job, output_dir = _require_completed_job(job_id)
    markdown_text, papers_payload = _load_result_artifacts(output_dir)
    html_fragment = render_survey_html(
        markdown_text,
        papers_payload,
        open_all_sections=True,
        asset_base_url=f"{output_dir.resolve().as_uri()}/",
    )
    document = render_html_document(html_fragment, str(job["topic"]))
    css_text = (STATIC_DIR / "app.css").read_text(encoding="utf-8")

    try:
        from weasyprint import CSS, HTML
    except Exception as exc:  # pragma: no cover - depends on optional dependency
        return JSONResponse(
            status_code=501,
            content={
                "detail": "Backend PDF generation is not available. Use browser print fallback.",
                "error": str(exc),
            },
        )

    try:
        pdf_bytes = HTML(string=document, base_url=str(output_dir.resolve())).write_pdf(
            stylesheets=[CSS(string=css_text)]
        )
    except Exception as exc:  # pragma: no cover - depends on optional system libraries
        return JSONResponse(
            status_code=501,
            content={
                "detail": "Backend PDF generation failed. Use browser print fallback.",
                "error": str(exc),
            },
        )

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="survey_{job_id}.pdf"'},
    )


def _require_completed_job(job_id: str) -> tuple[dict[str, object], Path]:
    job = job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job["status"] != "done":
        raise HTTPException(status_code=409, detail="Job is not complete.")
    paths = job_manager.get_paths(job_id)
    if paths is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    output_dir, _ = paths
    return job, output_dir


def _load_result_artifacts(output_dir: Path) -> tuple[str, dict[str, object]]:
    markdown_path = output_dir / "final_survey.md"
    papers_path = output_dir / "papers.json"
    if not markdown_path.exists() or not papers_path.exists():
        raise HTTPException(status_code=404, detail="Job result artifacts not found.")
    return (
        markdown_path.read_text(encoding="utf-8"),
        json.loads(papers_path.read_text(encoding="utf-8")),
    )


def _template_response(request: Request) -> HTMLResponse:
    try:
        return templates.TemplateResponse(request=request, name="index.html", context={})
    except TypeError:
        return templates.TemplateResponse("index.html", {"request": request})
