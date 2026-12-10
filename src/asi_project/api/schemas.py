"""Schematy Pydantic dla kontraktu API"""

from typing import Literal

from pydantic import BaseModel, Field

PersistenceMode = Literal["sql", "disabled"]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_version: str = Field(..., min_length=1)
    persistence: PersistenceMode
