"""Round-robin pool over multiple InternS2Client instances (one per API key).

Spreads concurrent calls across keys so a burst of parallel requests (e.g. one
per paper in the cards stage) doesn't pile up against a single key's rate
limit. Exposes the same duck-typed `chat`/`complete` interface as
InternS2Client, so it's a drop-in replacement anywhere an LLM is expected.
"""
from __future__ import annotations

import itertools
import threading
from typing import Any


class InternS2ClientPool:
    def __init__(self, clients: list[Any]) -> None:
        if not clients:
            raise ValueError("InternS2ClientPool requires at least one client.")
        self._clients = list(clients)
        self._lock = threading.Lock()
        self._cycle = itertools.cycle(range(len(self._clients)))

    def _next_client(self) -> Any:
        with self._lock:
            idx = next(self._cycle)
        return self._clients[idx]

    def chat(self, prompt: str) -> str:
        return self._next_client().chat(prompt)

    def complete(self, *args: Any, **kwargs: Any):
        return self._next_client().complete(*args, **kwargs)
