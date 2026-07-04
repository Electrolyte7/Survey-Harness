from __future__ import annotations

from typing import Any

import requests
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_fixed

from ..config import Settings


class InternS2Client:
    def __init__(self, settings: Settings) -> None:
        if not settings.intern_api_key:
            raise ValueError("INTERN_API_KEY is required to use InternS2Client.")
        self.api_url = settings.intern_api_url
        self.api_key = settings.intern_api_key
        self.model = settings.intern_model
        self.timeout = settings.intern_timeout

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_fixed(2),
        retry=retry_if_exception_type((requests.RequestException, RuntimeError)),
        reraise=True,
    )
    def chat(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You are a careful academic survey planning assistant."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        try:
            response = requests.post(
                self.api_url,
                headers=headers,
                json=payload,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise RuntimeError(f"Failed to call Intern-S2 API at {self.api_url}: {exc}") from exc

        if response.status_code >= 400:
            raise RuntimeError(
                f"Intern-S2 API returned HTTP {response.status_code}: {response.text}"
            )

        try:
            data: dict[str, Any] = response.json()
        except ValueError as exc:
            raise RuntimeError(f"Intern-S2 API returned non-JSON response: {response.text}") from exc

        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Intern-S2 API response missing message content: {data}") from exc
