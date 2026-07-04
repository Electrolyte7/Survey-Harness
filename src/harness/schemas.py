from __future__ import annotations

from pydantic import BaseModel, Field


class PlanOutput(BaseModel):
    topic: str
    normalized_topic: str = ""
    search_queries: list[str] = Field(default_factory=list)
    outline: list[str] = Field(default_factory=list)
    writing_constraints: list[str] = Field(default_factory=list)
