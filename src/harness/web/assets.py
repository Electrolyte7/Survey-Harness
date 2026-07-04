from __future__ import annotations

import re
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlparse

ALLOWED_IMAGE_MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".svg": "image/svg+xml",
    ".webp": "image/webp",
}
SVG_DANGEROUS_RE = re.compile(
    r"<\s*script\b|<\s*foreignObject\b|\son[a-z]+\s*=|javascript\s*:|data\s*:\s*text/html",
    re.IGNORECASE,
)


def resolve_figure_asset(output_dir: Path, asset_path: str) -> Path:
    normalized = normalize_figure_asset_path(asset_path)
    root = (Path(output_dir) / "figures").resolve()
    candidate = (Path(output_dir) / Path(*PurePosixPath(normalized).parts)).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError("Asset path escapes figures directory.") from exc
    if not candidate.exists() or not candidate.is_file():
        raise FileNotFoundError(normalized)
    if candidate.suffix.casefold() == ".svg" and not is_safe_svg(candidate):
        raise ValueError("Unsafe SVG asset.")
    return candidate


def normalize_figure_asset_path(asset_path: str) -> str:
    if not asset_path or "\x00" in asset_path or "\\" in asset_path:
        raise ValueError("Invalid asset path.")
    stripped = unquote(asset_path.strip())
    parsed = urlparse(stripped)
    if parsed.scheme or parsed.netloc or stripped.startswith("//"):
        raise ValueError("External asset URLs are not allowed.")
    pure = PurePosixPath(stripped)
    if pure.is_absolute():
        raise ValueError("Absolute asset paths are not allowed.")
    if any(part in {"", ".", ".."} for part in pure.parts):
        raise ValueError("Path traversal is not allowed.")
    if len(pure.parts) < 2 or pure.parts[0] != "figures":
        raise ValueError("Only figures assets are allowed.")
    if any(part.casefold() in {".env", "logs"} for part in pure.parts):
        raise ValueError("Forbidden asset path.")
    suffix = pure.suffix.casefold()
    if suffix not in ALLOWED_IMAGE_MEDIA_TYPES:
        raise ValueError("Unsupported image extension.")
    return pure.as_posix()


def media_type_for_path(path: Path) -> str:
    return ALLOWED_IMAGE_MEDIA_TYPES.get(path.suffix.casefold(), "application/octet-stream")


def is_safe_svg(path: Path) -> bool:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")[:200_000]
    except OSError:
        return False
    return SVG_DANGEROUS_RE.search(text) is None
