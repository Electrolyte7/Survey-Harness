from __future__ import annotations

import base64
import sys
from types import SimpleNamespace

from src.harness.llm.gpt_image import GPTImageClient

PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR"
    b"\x00\x00\x00\x01\x00\x00\x00\x01\x08\x04\x00\x00\x00\xb5\x1c\x0c\x02"
    b"\x00\x00\x00\x0bIDATx\xdac\xfc\xff\x1f\x00\x03\x03\x02\x00\xef\xbf\xa7\xdb"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)


def test_gpt_image_client_b64_json_saves_png(monkeypatch, tmp_path) -> None:
    seen: dict[str, object] = {}
    encoded = base64.b64encode(PNG_BYTES).decode("ascii")

    class FakeImages:
        def generate(self, **kwargs):
            seen["generate"] = kwargs
            return SimpleNamespace(data=[SimpleNamespace(b64_json=encoded)])

    class FakeOpenAI:
        def __init__(self, **kwargs):
            seen["init"] = kwargs
            self.images = FakeImages()

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))

    client = GPTImageClient(api_key="key", model="gpt-image-2", timeout=33)
    output = client.generate("Prompt", tmp_path / "overview.png", size="1536x1024", quality="medium")

    assert seen["init"] == {"api_key": "key", "timeout": 33}
    assert seen["generate"]["model"] == "gpt-image-2"
    assert seen["generate"]["output_format"] == "png"
    assert output.read_bytes() == PNG_BYTES


def test_gpt_image_client_url_response_downloads_image(monkeypatch, tmp_path) -> None:
    calls: list[dict[str, object]] = []

    class FakeResponse:
        def __init__(self, status_code: int, payload=None, content: bytes = b"") -> None:
            self.status_code = status_code
            self._payload = payload
            self.content = content
            self.text = "{}" if payload is not None else ""

        def json(self):
            return self._payload

    def fake_post(url, **kwargs):
        calls.append({"method": "post", "url": url, **kwargs})
        return FakeResponse(200, {"data": [{"url": "https://cdn.example.test/overview.png"}]})

    def fake_get(url, **kwargs):
        calls.append({"method": "get", "url": url, **kwargs})
        return FakeResponse(200, content=PNG_BYTES)

    monkeypatch.setattr("src.harness.llm.gpt_image.requests.post", fake_post)
    monkeypatch.setattr("src.harness.llm.gpt_image.requests.get", fake_get)

    client = GPTImageClient(
        api_key="key",
        model="gpt-image-2",
        timeout=300,
        base_url="https://image.example.test/v1",
        response_format="url",
    )
    output = client.generate("Prompt", tmp_path / "overview.png", size="1024x1024", quality="auto")

    assert output.read_bytes() == PNG_BYTES
    assert calls[0]["url"] == "https://image.example.test/v1/images/generations"
    assert calls[0]["json"]["response_format"] == "url"
    assert calls[1]["url"] == "https://cdn.example.test/overview.png"
