from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

from src.harness.skills.adapters.image_generation import (
    ResearchImageClient,
    build_image_generation_tools,
)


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
    artifact_path = Path(result["artifact_path"])
    assert artifact_path.read_bytes() == image_bytes
    call = session.calls[0]
    assert call["url"] == "https://agiapi.cloud/v1/responses"
    assert call["headers"]["Authorization"] == "Bearer unit-test-key"
    assert call["json"]["model"] == "gpt-5.5"
    assert call["json"]["tools"][0]["type"] == "image_generation"
    assert call["json"]["tools"][0]["model"] == "gpt-image-2"
    assert "scientific figure" in call["json"]["input"].lower()


def test_generate_research_figure_renders_survey_specific_prompt(tmp_path: Path) -> None:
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
        output_dir=tmp_path,
        session=session,
    )

    result = client.generate_research_figure(
        {
            "prompt": "Summarize tool-augmented literature review agents.",
            "figure_type": "taxonomy",
            "survey_topic": "LLM agents for automated literature reviews",
            "paper_context": "A survey paper comparing retrieval, planning, extraction, and synthesis modules.",
            "key_findings": ["retrieval quality dominates downstream synthesis", "tool failures require audit trails"],
            "taxonomy_nodes": ["Retrieval", "Planning", "Evidence extraction", "Synthesis", "Evaluation"],
            "caption": "Taxonomy of agentic literature review systems.",
            "constraints": ["do not invent model names", "keep all labels short"],
        }
    )

    assert result["ok"] is True
    rendered_prompt = session.calls[0]["json"]["input"]
    assert "Figure type: taxonomy" in rendered_prompt
    assert "hierarchical taxonomy" in rendered_prompt
    assert "LLM agents for automated literature reviews" in rendered_prompt
    assert "retrieval quality dominates downstream synthesis" in rendered_prompt
    assert "Retrieval, Planning, Evidence extraction, Synthesis, Evaluation" in rendered_prompt
    assert "Caption intent: Taxonomy of agentic literature review systems." in rendered_prompt
    assert "do not invent model names" in rendered_prompt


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
    client = ResearchImageClient(
        api_base_url="https://agiapi.cloud",
        api_key="unit-test-key",
        output_dir=tmp_path,
        session=session,
    )

    result = client.generate_research_figure(
        {
            "prompt": "Design a figure for retrieval-augmented survey agents.",
            "visual_goal": "Show how evidence moves from search results into verified synthesis.",
            "audience": "survey readers and paper reviewers",
            "evidence_ids": ["E12", "E19", "E31"],
            "panel_plan": [
                "Panel A: retrieval and screening funnel",
                "Panel B: evidence card extraction",
                "Panel C: synthesis with gap map",
            ],
            "layout": "three-panel horizontal flow",
            "must_include": ["evidence ids", "audit trail", "gap synthesis"],
            "must_not_include": ["fabricated citation counts", "fake paper titles"],
            "caption_style": "concise journal caption with panel letters",
            "figure_spec": {
                "panels": 3,
                "orientation": "landscape",
                "color_roles": ["inputs", "evidence", "synthesis"],
            },
        }
    )

    assert result["ok"] is True
    rendered_prompt = session.calls[0]["json"]["input"]
    assert "Figure planning spec" in rendered_prompt
    assert "Visual goal: Show how evidence moves from search results into verified synthesis." in rendered_prompt
    assert "Audience: survey readers and paper reviewers." in rendered_prompt
    assert "Evidence ids to preserve: E12, E19, E31." in rendered_prompt
    assert "Panel A: retrieval and screening funnel" in rendered_prompt
    assert "Layout: three-panel horizontal flow." in rendered_prompt
    assert "Must include: evidence ids, audit trail, gap synthesis." in rendered_prompt
    assert "Must not include: fabricated citation counts, fake paper titles." in rendered_prompt
    assert "Caption style: concise journal caption with panel letters." in rendered_prompt
    assert '"orientation": "landscape"' in rendered_prompt
    assert "If precise evidence is missing, create a conceptual schematic instead of inventing data." in rendered_prompt


def test_build_image_generation_tools_registers_research_tool() -> None:
    tools = build_image_generation_tools(
        ResearchImageClient(
            api_base_url="https://agiapi.cloud",
            api_key="unit-test-key",
            response_model="gpt-5.5",
        )
    )

    assert [tool.name for tool in tools] == ["generate_research_figure"]
    schema = tools[0].to_openai_tool()
    assert schema["function"]["parameters"]["required"] == ["prompt"]
    properties = schema["function"]["parameters"]["properties"]
    assert "figure_type" in properties
    assert "survey_topic" in properties
    assert "key_findings" in properties
    assert "taxonomy_nodes" in properties
    assert "caption" in properties
    assert "visual_goal" in properties
    assert "audience" in properties
    assert "evidence_ids" in properties
    assert "panel_plan" in properties
    assert "layout" in properties
    assert "must_include" in properties
    assert "must_not_include" in properties
    assert "caption_style" in properties
    assert "figure_spec" in properties
