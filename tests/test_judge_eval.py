from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import src.harness.judge_eval as judge_eval
from src.harness.judge_eval import (
    OpenAICompatibleJudgeClient,
    JudgeError,
    build_survey_judge_payload,
    citation_precheck,
    evaluate_and_write_survey_artifacts,
    evaluate_survey_artifacts,
    parse_judge_json,
    render_judge_markdown,
)


class FakeResponse:
    def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self) -> dict[str, Any]:
        return self._payload


class FakeSession:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"method": "GET", "url": url, **kwargs})
        return FakeResponse(200, {"data": [{"id": "gpt-5.5"}, {"id": "gpt-5.4-mini"}]})

    def post(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"method": "POST", "url": url, **kwargs})
        return FakeResponse(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "overall_score": 4,
                                    "rubric_scores": {"citation_support": 5},
                                    "findings": [{"severity": "medium", "message": "Needs broader coverage."}],
                                    "repair_actions": ["add missing comparison table"],
                                }
                            )
                        }
                    }
                ],
                "model": "gpt-5.5",
            },
        )


def test_openai_compatible_judge_discovers_models_and_scores_json() -> None:
    session = FakeSession()
    client = OpenAICompatibleJudgeClient(
        api_base_url="https://agiapi.cloud",
        api_key="unit-test-key",
        model="gpt-5.5",
        session=session,
    )

    assert client.list_models() == ["gpt-5.5", "gpt-5.4-mini"]
    result = client.judge_json(system="You are a judge.", user="Evaluate this survey.", temperature=0)

    assert result["overall_score"] == 4
    assert result["model"] == "gpt-5.5"
    post_call = session.calls[1]
    assert post_call["url"] == "https://agiapi.cloud/v1/chat/completions"
    assert post_call["headers"]["Authorization"] == "Bearer unit-test-key"
    assert post_call["json"]["model"] == "gpt-5.5"


def test_judge_does_not_fall_back_to_image_api_env(monkeypatch) -> None:
    monkeypatch.setattr(judge_eval, "load_dotenv", lambda dotenv_path=None: True)
    for key in ["JUDGE_API_BASE_URL", "JUDGE_API_KEY", "OPENAI_API_BASE_URL", "OPENAI_API_KEY"]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("OPENAI_IMAGE_API_BASE_URL", "https://image.example")
    monkeypatch.setenv("OPENAI_IMAGE_API_KEY", "image-key")

    client = OpenAICompatibleJudgeClient(session=FakeSession())

    assert client.api_base_url == "https://api.openai.com"
    assert client.api_key is None
    with pytest.raises(JudgeError, match="JUDGE_API_KEY or OPENAI_API_KEY"):
        client.judge_json(system="judge", user="survey")


def test_build_survey_judge_payload_mentions_evidence_and_matrix_checks() -> None:
    payload = build_survey_judge_payload(
        topic="LLM agents for literature review",
        artifacts={
            "plan": {"outline": ["Introduction", "Evidence synthesis"]},
            "draft": "Agents improve screening [E001].",
            "evidence": [{"evidence_id": "E001", "text": "Agents improve screening."}],
            "literature_matrix": {"rows": [{"source_ref": "doi:10/x", "evidence_ids": ["E001"]}]},
        },
    )

    assert "citation_support" in payload["system"]
    assert "literature matrix" in payload["system"].lower()
    assert "LLM agents for literature review" in payload["user"]
    assert "E001" in payload["user"]
    assert "citation_precheck" in payload["user"]


def test_parse_judge_json_accepts_fenced_json() -> None:
    parsed = parse_judge_json(
        """```json
        {"overall_score": 3, "rubric_scores": {"coverage": 2}}
        ```"""
    )

    assert parsed["overall_score"] == 3
    assert parsed["rubric_scores"]["coverage"] == 2


def test_evaluate_survey_artifacts_loads_known_files(tmp_path: Path) -> None:
    (tmp_path / "plan.json").write_text(json.dumps({"outline": ["A"]}), encoding="utf-8")
    (tmp_path / "report.md").write_text("# Survey\nClaim [E001]", encoding="utf-8")
    (tmp_path / "evidence.jsonl").write_text('{"evidence_id":"E001","text":"Claim"}\n', encoding="utf-8")
    (tmp_path / "literature_matrix.json").write_text(json.dumps({"rows": []}), encoding="utf-8")
    client = OpenAICompatibleJudgeClient(
        api_base_url="https://agiapi.cloud",
        api_key="unit-test-key",
        model="gpt-5.5",
        session=FakeSession(),
    )

    result = evaluate_survey_artifacts(run_dir=tmp_path, topic="World Models", client=client)

    assert result["ok"] is True
    assert result["judge"]["overall_score"] == 4
    assert result["loaded_artifacts"] == ["plan", "draft", "evidence", "literature_matrix"]
    assert result["precheck"]["citation_link_precision"] == 1.0


def test_citation_precheck_flags_unknown_citations_and_matrix_gaps() -> None:
    result = citation_precheck(
        {
            "draft": "Supported [E001]. Missing [E999].",
            "evidence": [{"evidence_id": "E001", "text": "Supported."}],
            "literature_matrix": {
                "rows": [
                    {"source_ref": "doi:10/x", "evidence_ids": ["E001"]},
                    {"source_ref": "", "evidence_ids": []},
                ]
            },
        }
    )

    assert result["citation_link_precision"] == 0.5
    assert result["unknown_citation_ids"] == ["E999"]
    assert result["matrix_rows_missing_source"] == [1]
    assert result["matrix_rows_missing_evidence_ids"] == [1]


def test_citation_precheck_resolves_numeric_citations_from_markdown_map() -> None:
    result = citation_precheck(
        {
            "draft": "Supported claim [1]. Unknown claim [2].\n\n## Appendix: citation map\n- [1] `paper-a#0`",
            "evidence": [{"evidence_id": "paper-a#0", "text": "Supported."}],
        }
    )

    assert result["citation_count"] == 2
    assert result["known_citation_count"] == 1
    assert result["unknown_citation_ids"] == ["[2]"]
    assert result["citation_link_precision"] == 0.5


def test_evaluate_and_write_survey_artifacts_writes_json_and_markdown(tmp_path: Path) -> None:
    (tmp_path / "plan.json").write_text(json.dumps({"outline": ["A"]}), encoding="utf-8")
    (tmp_path / "report.md").write_text("# Survey\nClaim [E001]", encoding="utf-8")
    (tmp_path / "evidence.jsonl").write_text('{"evidence_id":"E001","text":"Claim"}\n', encoding="utf-8")
    client = OpenAICompatibleJudgeClient(
        api_base_url="https://agiapi.cloud",
        api_key="unit-test-key",
        model="gpt-5.5",
        session=FakeSession(),
    )

    result = evaluate_and_write_survey_artifacts(run_dir=tmp_path, topic="World Models", client=client)

    assert result["ok"] is True
    assert (tmp_path / "judge_report.json").exists()
    assert (tmp_path / "judge_report.md").exists()
    markdown = (tmp_path / "judge_report.md").read_text(encoding="utf-8")
    assert "# Judge Report" in markdown
    assert "Overall Score: 4/5" in markdown


def test_render_judge_markdown_includes_precheck_and_repairs() -> None:
    markdown = render_judge_markdown(
        {
            "topic": "World Models",
            "judge": {
                "overall_score": 2,
                "rubric_scores": {"citation_support": 1},
                "findings": [{"severity": "high", "category": "citation_support", "message": "Bad cite"}],
                "repair_actions": ["rewrite unsupported claim"],
                "model": "gpt-5.5",
            },
            "precheck": {"citation_link_precision": 0.5, "unknown_citation_ids": ["E404"]},
        }
    )

    assert "gpt-5.5" in markdown
    assert "citation_support" in markdown
    assert "E404" in markdown
    assert "rewrite unsupported claim" in markdown
