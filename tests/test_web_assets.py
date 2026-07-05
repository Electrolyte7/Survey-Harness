from __future__ import annotations

from pathlib import Path

import pytest

from src.harness.web.assets import (
    media_type_for_path,
    normalize_image_asset_path,
    resolve_image_asset,
)


PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR"
    b"\x00\x00\x00\x01\x00\x00\x00\x01\x08\x04\x00\x00\x00\xb5\x1c\x0c\x02"
    b"\x00\x00\x00\x0bIDATx\xdac\xfc\xff\x1f\x00\x03\x03\x02\x00\xef\xbf\xa7\xdb"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)


def test_resolve_image_asset_allows_figures_and_overview(tmp_path: Path) -> None:
    (tmp_path / "figures").mkdir()
    (tmp_path / "overview").mkdir()
    (tmp_path / "figures" / "demo.png").write_bytes(PNG_BYTES)
    (tmp_path / "overview" / "overview.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg"><rect width="10" height="10"/></svg>',
        encoding="utf-8",
    )

    figure = resolve_image_asset(tmp_path, "figures/demo.png")
    overview = resolve_image_asset(tmp_path, "overview/overview.svg")

    assert figure == (tmp_path / "figures" / "demo.png").resolve()
    assert overview == (tmp_path / "overview" / "overview.svg").resolve()
    assert media_type_for_path(figure) == "image/png"


@pytest.mark.parametrize(
    "path",
    [
        "",
        "../secret.png",
        "figures/../secret.png",
        "/tmp/demo.png",
        "https://example.com/demo.png",
        "//example.com/demo.png",
        "data:image/png;base64,abc",
        "private/demo.png",
        "figures/note.txt",
        "figures\\demo.png",
        "figures/%2e%2e/secret.png",
    ],
)
def test_normalize_image_asset_path_rejects_unsafe_paths(path: str) -> None:
    with pytest.raises(ValueError):
        normalize_image_asset_path(path)


def test_resolve_image_asset_rejects_missing_and_unsafe_svg(tmp_path: Path) -> None:
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures" / "bad.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" onload="alert(1)"></svg>',
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError):
        resolve_image_asset(tmp_path, "figures/missing.png")
    with pytest.raises(ValueError):
        resolve_image_asset(tmp_path, "figures/bad.svg")
