from __future__ import annotations

from pydantic import BaseModel


class PlanOutput(BaseModel):
    topic: str
    normalized_topic: str
    search_queries: list[str]
    outline: list[str]
    writing_constraints: list[str]
