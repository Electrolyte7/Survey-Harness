from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .utils.io import ensure_dir, write_json


@dataclass
class RunArtifacts:
    root: Path

    def __post_init__(self) -> None:
        ensure_dir(self.root)

    def path(self, name: str) -> Path:
        return self.root / name

    def write_json(self, name: str, payload: dict[str, Any]) -> Path:
        path = self.path(name)
        write_json(path, payload)
        return path

    def write_text(self, name: str, text: str) -> Path:
        path = self.path(name)
        ensure_dir(path.parent)
        path.write_text(text, encoding="utf-8")
        return path

    def write_markdown(self, name: str, markdown: str) -> Path:
        return self.write_text(name, markdown)
