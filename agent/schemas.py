"""Structured agent output schemas (pydantic): claims carry query lineage."""

from __future__ import annotations

from pydantic import BaseModel, Field

__all__ = ["Claim", "Report"]


class Claim(BaseModel):
    """One numeric claim: value, unit, and the producing query_id."""

    statement: str = Field(min_length=1)
    value: float
    unit: str = Field(min_length=1)
    query_id: str = Field(min_length=1)


class Report(BaseModel):
    """An agent report: free-text summary plus verifiable numeric claims."""

    summary: str = Field(min_length=1)
    claims: list[Claim] = Field(default_factory=list)
    abstained: bool = False
