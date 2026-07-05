from __future__ import annotations

import json

from src.harness import config
from src.harness.pipeline import HarnessPipeline


def _offline_pipeline(tmp_path, monkeypatch) -> HarnessPipeline:
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setattr(config, "load_dotenv", lambda dotenv_path=None: True)
    monkeypatch.delenv("INTERN_S2_API_KEY", raising=False)
    monkeypatch.delenv("INTERN_API_KEY", raising=False)
    monkeypatch.delenv("INTERN_S2_API_KEYS", raising=False)
    monkeypatch.delenv("SCIVERSE_API_TOKEN", raising=False)
    return HarnessPipeline(offline=True)


def test_run_all_writes_grounded_literature_matrix_artifact(tmp_path, monkeypatch) -> None:
    pipeline = _offline_pipeline(tmp_path, monkeypatch)

    pipeline.run_all("World Models")

    matrix_path = tmp_path / "out" / "literature_matrix.json"
    assert matrix_path.exists()
    matrix = json.loads(matrix_path.read_text(encoding="utf-8"))
    assert matrix["ok"] is True
    assert matrix["row_count"] > 0
    assert "Source Ref" in matrix["columns"]
    assert "Evidence IDs" in matrix["columns"]
    assert all(row["source_ref"] for row in matrix["rows"])
    assert any(row["evidence_ids"] for row in matrix["rows"])
