from __future__ import annotations

import json
import logging
import re
from typing import Callable


def extract_json(text) -> dict:
    """Best-effort extraction of a JSON object from a raw LLM reply.

    Handles plain JSON, ```json fenced blocks, JSON embedded in prose, and
    non-string / empty input. Raises ValueError when nothing parseable is found
    (json.JSONDecodeError is a subclass of ValueError).

    All LLM stages in this harness are prompted to return a single top-level
    JSON *object*, so this always returns a ``dict``.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Expected a non-empty string response, got: {text!r}")

    s = text.strip()

    # Unwrap a single ```json ... ``` / ``` ... ``` fenced block.
    fenced = re.match(r"^```[a-zA-Z0-9]*\s*(.*?)\s*```$", s, re.DOTALL)
    if fenced:
        s = fenced.group(1).strip()

    # Fast path: the whole reply is already valid JSON.
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass

    # Fallback: grab the outermost { ... } span and try that.
    start, end = s.find("{"), s.rfind("}")
    if start != -1 and end != -1 and end > start:
        span = s[start : end + 1]
        try:
            return json.loads(span)
        except json.JSONDecodeError:
            # Repair a common LLM slip: trailing commas before } or ].
            repaired = re.sub(r",(\s*[}\]])", r"\1", span)
            return json.loads(repaired)  # may still raise; caller handles fallback

    raise ValueError("No JSON object found in LLM response.")


def call_json(
    llm,
    build_prompt: Callable[[bool], str],
    *,
    max_retries: int = 1,
    logger: logging.Logger | None = None,
    stage: str = "stage",
) -> dict:
    """Call ``llm.chat`` and parse a JSON object, retrying once with a stricter
    prompt on failure. Raises the last error if every attempt fails — callers
    are expected to wrap this and fall back to a safe, grounded default (the
    same discipline as ``PlannerAgent``).

    ``build_prompt(retry)`` receives ``True`` on retry attempts.
    """
    last: Exception | None = None
    for attempt in range(max_retries + 1):
        prompt = build_prompt(attempt > 0)
        try:
            raw = llm.chat(prompt)
            return extract_json(raw)
        except Exception as exc:  # parse / validation / transport
            last = exc
            if logger:
                logger.warning("%s attempt %d failed: %s", stage, attempt + 1, exc)
    raise last if last is not None else RuntimeError(f"{stage}: call_json failed")
