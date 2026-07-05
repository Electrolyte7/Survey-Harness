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


def test_default_image_gateway_base_url_is_proxy_friendly(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPENAI_IMAGE_API_BASE_URL", "https://agiapi.cloud")
    session = FakeSession(
        FakeResponse(
            200,
            {
                "output": [
                    {
                        "type": "image_generation_call",
                        "result": base64.b64encode(b"x").decode("ascii"),
                    }
                ]
            },
        )
    )
    client = ResearchImageClient(api_key="unit-test-key", response_model="gpt-5.5", output_dir=tmp_path, session=session)

    result = client.generate_research_figure({"prompt": "A proxy-routed survey figure."})

    assert result["ok"] is True
    assert session.calls[0]["url"] == "https://agiapi.cloud/v1/responses"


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
