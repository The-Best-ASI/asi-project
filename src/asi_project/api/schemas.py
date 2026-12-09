"""Schematy Pydantic dla kontraktu API"""

from typing import Literal

from pydantic import BaseModel

PersistenceMode = Literal["sql", "disabled"]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_version: str
    persistence: PersistenceMode
