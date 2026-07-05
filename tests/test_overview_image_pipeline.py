from __future__ import annotations

import json

from src.harness import config
from src.harness.pipeline import HarnessPipeline


def _offline_pipeline(tmp_path, monkeypatch) -> HarnessPipeline:
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("ENABLE_OVERVIEW_IMAGE", "1")
    monkeypatch.setattr(config, "load_dotenv", lambda dotenv_path=None: True)
    monkeypatch.delenv("INTERN_S2_API_KEY", raising=False)
    monkeypatch.delenv("INTERN_API_KEY", raising=False)
    monkeypatch.delenv("INTERN_S2_API_KEYS", raising=False)
    monkeypatch.delenv("SCIVERSE_API_TOKEN", raising=False)
    return HarnessPipeline(offline=True)


class FakeImageClient:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def generate_research_figure(self, arguments):
        self.calls.append(arguments)
        return self.result


def test_run_overview_image_uses_existing_image_skill_contract(tmp_path, monkeypatch) -> None:
    pipeline = _offline_pipeline(tmp_path, monkeypatch)
    plan = pipeline.run_plan("World Models")
    discovery = pipeline.run_discover("World Models", plan=plan)
    cards, evidences = pipeline.run_cards("World Models", discovery=discovery)
    taxonomy = pipeline.run_taxonomy("World Models", cards=cards)
    draft = pipeline.run_write("World Models", plan=plan, evidences=evidences)
    verified = pipeline.run_verify("World Models", draft=draft, evidences=evidences)
    client = FakeImageClient(
        {
            "ok": True,
            "artifact_path": str(tmp_path / "out" / "overview" / "overview.png"),
            "prompt_path": str(tmp_path / "out" / "overview" / "overview.png.prompt.json"),
        }
    )

    result = pipeline.run_overview_image(
        "World Models",
        discovery=discovery,
        cards=cards,
        taxonomy=taxonomy,
        verified=verified,
        evidences=evidences,
        client=client,
    )

    assert result["ok"] is True
    assert client.calls
    assert client.calls[0]["figure_type"] in {"taxonomy", "evidence_gap_map", "framework"}
    assert client.calls[0]["survey_topic"] == "World Models"
    assert client.calls[0]["filename"] == "overview.png"
    assert (tmp_path / "out" / "overview_image.json").exists()


def test_render_auto_generates_overview_image_when_enabled(tmp_path, monkeypatch) -> None:
    pipeline = _offline_pipeline(tmp_path, monkeypatch)

    class AutoFakeClient:
        def __init__(self, *args, **kwargs):
            self.output_dir = kwargs.get("output_dir")

        def generate_research_figure(self, arguments):
            path = self.output_dir / "overview.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fake-png")
            return {"ok": True, "artifact_path": str(path), "prompt_path": str(path) + ".prompt.json"}

    import src.harness.pipeline as pipeline_mod

    monkeypatch.setattr(pipeline_mod, "ResearchImageClient", AutoFakeClient)
    paths = pipeline.run_all("World Models")

    out = tmp_path / "out"
    metadata = json.loads((out / "overview_image.json").read_text(encoding="utf-8"))
    assert metadata["ok"] is True
    assert (out / "overview" / "overview.png").exists()
    assert "data:image/png;base64," in (out / "report.html").read_text(encoding="utf-8")
    assert paths["html"].endswith("report.html")


def test_overview_image_failure_does_not_block_render(tmp_path, monkeypatch) -> None:
    pipeline = _offline_pipeline(tmp_path, monkeypatch)

    class FailingClient:
        def __init__(self, *args, **kwargs):
            pass

        def generate_research_figure(self, arguments):
            return {"ok": False, "error_type": "HTTPError", "message": "boom", "retryable": True}

    import src.harness.pipeline as pipeline_mod

    monkeypatch.setattr(pipeline_mod, "ResearchImageClient", FailingClient)
    paths = pipeline.run_all("World Models")

    out = tmp_path / "out"
    metadata = json.loads((out / "overview_image.json").read_text(encoding="utf-8"))
    assert metadata["ok"] is False
    assert (out / "report.html").exists()
    assert paths["html"].endswith("report.html")
