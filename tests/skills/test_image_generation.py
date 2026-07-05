from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

from src.harness.skills.adapters.image_generation import ResearchImageClient, build_image_generation_tools


class FakeResponse:
    def __init__(
        self,
        status_code: int,
        payload: dict[str, Any],
        *,
        content: bytes = b"",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload)
        self.content = content
        self.headers = headers or {}

    def json(self) -> dict[str, Any]:
        return self._payload


class FakeSession:
    def __init__(self, response: FakeResponse, get_response: FakeResponse | None = None) -> None:
        self.response = response
        self.get_response = get_response
        self.calls: list[dict[str, Any]] = []

    def post(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"url": url, **kwargs})
        return self.response

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"method": "GET", "url": url, **kwargs})
        if self.get_response is None:
            raise AssertionError("Unexpected GET")
        return self.get_response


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


def test_generate_research_figure_can_use_images_generation_endpoint(tmp_path: Path) -> None:
    session = FakeSession(
        FakeResponse(
            200,
            {
                "data": [
                    {
                        "b64_json": base64.b64encode(b"fake-png-from-images-api").decode("ascii"),
                    }
                ]
            },
        )
    )
    client = ResearchImageClient(
        api_base_url="https://image.wucur.com",
        api_key="unit-test-key",
        image_model="gpt-image-2",
        output_dir=tmp_path,
        api_style="images",
        session=session,
    )

    result = client.generate_research_figure(
        {
            "prompt": "A journal-style taxonomy figure for world models.",
            "filename": "taxonomy.png",
            "size": "1024x1024",
            "quality": "auto",
        }
    )

    assert result["ok"] is True
    assert Path(result["artifact_path"]).read_bytes() == b"fake-png-from-images-api"
    call = session.calls[0]
    assert call["url"] == "https://image.wucur.com/v1/images/generations"
    assert call["headers"]["Authorization"] == "Bearer unit-test-key"
    assert call["json"]["model"] == "gpt-image-2"
    assert call["json"]["response_format"] == "b64_json"
    assert "scientific figure" in call["json"]["prompt"].lower()


def test_generate_research_figure_accepts_base_url_with_v1_prefix(tmp_path: Path) -> None:
    session = FakeSession(
        FakeResponse(
            200,
            {
                "data": [
                    {
                        "b64_json": base64.b64encode(b"fake-png").decode("ascii"),
                    }
                ]
            },
        )
    )
    client = ResearchImageClient(
        api_base_url="https://image.wucur.com/v1",
        api_key="unit-test-key",
        image_model="gpt-image-2",
        output_dir=tmp_path,
        api_style="images",
        session=session,
    )

    result = client.generate_research_figure({"prompt": "A small taxonomy diagram."})

    assert result["ok"] is True
    assert session.calls[0]["url"] == "https://image.wucur.com/v1/images/generations"


def test_generate_research_figure_downloads_url_image_response(tmp_path: Path) -> None:
    session = FakeSession(
        FakeResponse(200, {"data": [{"url": "https://cdn.example/figure.png"}]}),
        get_response=FakeResponse(
            200,
            {},
            content=b"downloaded-png",
            headers={"content-type": "image/png"},
        ),
    )
    client = ResearchImageClient(
        api_base_url="https://image.wucur.com",
        api_key="unit-test-key",
        image_model="gpt-image-2",
        output_dir=tmp_path,
        api_style="images",
        image_response_format="url",
        session=session,
    )

    result = client.generate_research_figure(
        {
            "prompt": "A compact evidence-gap map for a survey.",
            "filename": "gap-map.png",
        }
    )

    assert result["ok"] is True
    assert result["source_url"] == "https://cdn.example/figure.png"
    assert Path(result["artifact_path"]).read_bytes() == b"downloaded-png"
    assert session.calls[0]["json"]["response_format"] == "url"
    assert session.calls[1]["method"] == "GET"
    assert session.calls[1]["url"] == "https://cdn.example/figure.png"


def test_generate_research_figure_can_use_images_edit_endpoint(tmp_path: Path) -> None:
    reference = tmp_path / "input.png"
    reference.write_bytes(b"reference-png")
    session = FakeSession(
        FakeResponse(
            200,
            {
                "data": [
                    {
                        "b64_json": base64.b64encode(b"edited-png").decode("ascii"),
                    }
                ]
            },
        )
    )
    client = ResearchImageClient(
        api_base_url="https://image.wucur.com",
        api_key="unit-test-key",
        image_model="gpt-image-2",
        output_dir=tmp_path,
        api_style="images",
        session=session,
    )

    result = client.generate_research_figure(
        {
            "prompt": "Turn this rough figure into a clean literature-review schematic.",
            "input_image_path": str(reference),
            "filename": "edited.png",
        }
    )

    assert result["ok"] is True
    assert Path(result["artifact_path"]).read_bytes() == b"edited-png"
    call = session.calls[0]
    assert call["url"] == "https://image.wucur.com/v1/images/edits"
    assert call["data"]["model"] == "gpt-image-2"
    assert call["files"][0][0] == "image"
    assert call["files"][0][1][0] == "input.png"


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
