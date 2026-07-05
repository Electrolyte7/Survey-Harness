from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

from src.harness.skills.adapters.image_generation import ResearchImageClient, build_image_generation_tools


class FakeResponse:
    def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self) -> dict[str, Any]:
        return self._payload


class FakeSession:
    def __init__(self, response: FakeResponse) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def post(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"url": url, **kwargs})
        return self.response


def test_generate_research_figure_uses_responses_image_generation_tool(tmp_path: Path) -> None:
    image_bytes = b"fake-png"
    session = FakeSession(
        FakeResponse(
            200,
            {
                "output": [
                    {
                        "type": "image_generation_call",
                        "result": base64.b64encode(image_bytes).decode("ascii"),
                    }
                ]
            },
        )
    )
    client = ResearchImageClient(
        api_base_url="https://agiapi.cloud",
        api_key="unit-test-key",
        response_model="gpt-5.5",
        image_model="gpt-image-2",
        output_dir=tmp_path,
        session=session,
    )

    result = client.generate_research_figure(
        {
            "prompt": "A clean schematic of a world model agent loop.",
            "filename": "world-model-loop.png",
            "size": "1024x1024",
        }
    )

    assert result["ok"] is True
    assert Path(result["artifact_path"]).read_bytes() == image_bytes
    call = session.calls[0]
    assert call["url"] == "https://agiapi.cloud/v1/responses"
    assert call["headers"]["Authorization"] == "Bearer unit-test-key"
    assert call["json"]["model"] == "gpt-5.5"
    assert call["json"]["tools"][0]["type"] == "image_generation"
    assert call["json"]["tools"][0]["model"] == "gpt-image-2"
    assert "scientific figure" in call["json"]["input"].lower()


def test_generate_research_figure_renders_lightweight_planning_spec(tmp_path: Path) -> None:
    image_bytes = b"fake-png"
    session = FakeSession(
        FakeResponse(
            200,
            {
                "output": [
                    {
                        "type": "image_generation_call",
                        "result": base64.b64encode(image_bytes).decode("ascii"),
                    }
                ]
            },
        )
    )
    client = ResearchImageClient(api_base_url="https://agiapi.cloud", api_key="unit-test-key", output_dir=tmp_path, session=session)

    result = client.generate_research_figure(
        {
            "prompt": "Design a figure for retrieval-augmented survey agents.",
            "figure_type": "taxonomy",
            "survey_topic": "LLM agents for automated literature reviews",
            "key_findings": ["retrieval quality dominates downstream synthesis", "tool failures require audit trails"],
            "taxonomy_nodes": ["Retrieval", "Planning", "Evidence extraction", "Synthesis", "Evaluation"],
            "caption": "Taxonomy of agentic literature review systems.",
            "visual_goal": "Show how evidence moves from search results into verified synthesis.",
            "audience": "survey readers and paper reviewers",
            "evidence_ids": ["E12", "E19", "E31"],
            "panel_plan": ["Panel A: retrieval", "Panel B: extraction", "Panel C: synthesis"],
            "layout": "three-panel horizontal flow",
            "must_include": ["evidence ids", "audit trail", "gap synthesis"],
            "must_not_include": ["fabricated citation counts", "fake paper titles"],
            "caption_style": "concise journal caption with panel letters",
            "figure_spec": {"panels": 3, "orientation": "landscape"},
            "constraints": ["do not invent model names", "keep all labels short"],
        }
    )

    assert result["ok"] is True
    rendered_prompt = session.calls[0]["json"]["input"]
    assert "Figure type: taxonomy" in rendered_prompt
    assert "hierarchical taxonomy" in rendered_prompt
    assert "LLM agents for automated literature reviews" in rendered_prompt
    assert "retrieval quality dominates downstream synthesis" in rendered_prompt
    assert "Evidence ids to preserve: E12, E19, E31." in rendered_prompt
    assert "Must not include: fabricated citation counts, fake paper titles." in rendered_prompt
    assert '"orientation": "landscape"' in rendered_prompt
    assert "If precise evidence is missing, create a conceptual schematic instead of inventing data." in rendered_prompt


def test_generate_research_figure_without_key_returns_structured_error(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_IMAGE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client = ResearchImageClient(api_key="", output_dir=tmp_path)

    result = client.generate_research_figure({"prompt": "A taxonomy figure."})

    assert result["ok"] is False
    assert result["error_type"] == "AuthError"
    assert result["retryable"] is False


def test_build_image_generation_tools_registers_research_tool() -> None:
    tools = build_image_generation_tools(ResearchImageClient(api_base_url="https://agiapi.cloud", api_key="unit-test-key"))

    assert [tool.name for tool in tools] == ["generate_research_figure"]
    assert tools[0].group == "visualization"
    assert tools[0].stage_tags == ("synthesize", "export")
    schema = tools[0].to_openai_tool()
    properties = schema["function"]["parameters"]["properties"]
    assert schema["function"]["parameters"]["required"] == ["prompt"]
    assert "figure_type" in properties
    assert "survey_topic" in properties
    assert "evidence_ids" in properties
    assert "figure_spec" in properties
