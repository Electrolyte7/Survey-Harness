"""Stdlib-level unit tests for the image-asset security guards.

The upstream branch only exercised these via a FastAPI route; the current base
serves images from a stdlib http.server (or inlines them as data URIs), so we
test the pure functions directly — they are the whole security boundary.
"""
from __future__ import annotations

import pytest

from src.harness.web.assets import (
    is_safe_svg,
    media_type_for_path,
    normalize_image_asset_path,
    resolve_image_asset,
)


# --- normalize_image_asset_path -------------------------------------------


@pytest.mark.parametrize("ok", ["figures/fig1.png", "overview/overview.svg", "figures/sub/x.jpeg"])
def test_normalize_accepts_allowed_dirs_and_extensions(ok: str) -> None:
    assert normalize_image_asset_path(ok) == ok


@pytest.mark.parametrize(
    "bad",
    [
        "../figures/x.png",         # traversal
        "figures/../../etc/passwd", # traversal
        "/etc/passwd",              # absolute
        "figures\\x.png",           # backslash
        "http://evil/x.png",        # external scheme
        "//evil/x.png",             # protocol-relative
        "logs/run.log",             # wrong prefix
        "notes/x.png",              # dir not allowed
        "figures/x.txt",            # bad extension
        "figures",                  # single segment (no file)
        "",                         # empty
        "figures/\x00.png",         # null byte
        "overview/.env",            # forbidden name + bad ext
    ],
)
def test_normalize_rejects_unsafe_paths(bad: str) -> None:
    with pytest.raises(ValueError):
        normalize_image_asset_path(bad)


# --- media_type_for_path ---------------------------------------------------


def test_media_type_for_path(tmp_path) -> None:
    assert media_type_for_path(tmp_path / "a.png") == "image/png"
    assert media_type_for_path(tmp_path / "a.SVG") == "image/svg+xml"  # case-insensitive
    assert media_type_for_path(tmp_path / "a.bin") == "application/octet-stream"


# --- is_safe_svg -----------------------------------------------------------


def test_is_safe_svg_true_for_plain_svg(tmp_path) -> None:
    p = tmp_path / "ok.svg"
    p.write_text("<svg xmlns='http://www.w3.org/2000/svg'><rect/></svg>", encoding="utf-8")
    assert is_safe_svg(p) is True


@pytest.mark.parametrize(
    "payload",
    [
        "<svg><script>alert(1)</script></svg>",
        "<svg onload='x()'></svg>",
        "<svg><foreignObject></foreignObject></svg>",
        "<svg><a href='javascript:alert(1)'/></svg>",
    ],
)
def test_is_safe_svg_false_for_dangerous_svg(tmp_path, payload: str) -> None:
    p = tmp_path / "bad.svg"
    p.write_text(payload, encoding="utf-8")
    assert is_safe_svg(p) is False


# --- resolve_image_asset ---------------------------------------------------


def test_resolve_image_asset_returns_real_file(tmp_path) -> None:
    (tmp_path / "figures").mkdir()
    f = tmp_path / "figures" / "f.png"
    f.write_bytes(b"\x89PNG\r\n")
    assert resolve_image_asset(tmp_path, "figures/f.png") == f.resolve()


def test_resolve_image_asset_missing_file_raises(tmp_path) -> None:
    (tmp_path / "figures").mkdir()
    with pytest.raises(FileNotFoundError):
        resolve_image_asset(tmp_path, "figures/nope.png")


def test_resolve_image_asset_rejects_traversal(tmp_path) -> None:
    with pytest.raises(ValueError):
        resolve_image_asset(tmp_path, "../secrets.png")


def test_resolve_image_asset_rejects_unsafe_svg(tmp_path) -> None:
    (tmp_path / "overview").mkdir()
    (tmp_path / "overview" / "bad.svg").write_text("<svg onload='x()'></svg>", encoding="utf-8")
    with pytest.raises(ValueError):
        resolve_image_asset(tmp_path, "overview/bad.svg")
