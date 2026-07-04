from __future__ import annotations

import json
import re
from typing import Any


def extract_json_with_markers(text: str) -> dict[str, Any]:
    """Extract a JSON object from strict markers, fences, or surrounding prose."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Expected a non-empty string response, got: {text!r}")

    candidates: list[str] = []
    stripped = text.strip()

    marker_match = re.search(r"BEGIN_JSON\s*(.*?)\s*END_JSON", stripped, flags=re.DOTALL | re.IGNORECASE)
    if marker_match:
        candidates.append(marker_match.group(1).strip())

    candidates.extend(
        match.group(1).strip()
        for match in re.finditer(r"```(?:json|JSON)?\s*(.*?)\s*```", stripped, flags=re.DOTALL)
    )
    candidates.append(stripped)

    balanced = _balanced_json_object(stripped)
    if balanced:
        candidates.append(balanced)

    errors: list[Exception] = []
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as exc:
            errors.append(exc)
            continue
        if isinstance(parsed, dict):
            return parsed
        errors.append(ValueError(f"Expected JSON object, got {type(parsed).__name__}."))

    raise ValueError(f"No JSON object found in LLM response. Last error: {errors[-1] if errors else 'n/a'}")


def _balanced_json_object(text: str) -> str | None:
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        for idx in range(start, len(text)):
            char = text[idx]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return text[start : idx + 1]
        start = text.find("{", start + 1)
    return None
