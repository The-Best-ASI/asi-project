"""Aplikacja FastAPI udostępniająca model produkcyjny."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request

from asi_project.api.model_loader import load_production_model
from asi_project.api.schemas import HealthResponse, PersistenceMode

DEFAULT_MODEL_VERSION = "not-loaded"
DEFAULT_PERSISTENCE_MODE: PersistenceMode = "disabled"
API_VERSION = "0.1.0"


def create_app(
    *,
    model: Any = None,
    model_version: str = DEFAULT_MODEL_VERSION,
    model_package_dir: Path | str | None = None,
    auto_load_model: bool = True,
    persistence_mode: PersistenceMode = DEFAULT_PERSISTENCE_MODE,
) -> FastAPI:
    """Tworzy instancję aplikacji FastAPI z jednorazowym ładowaniem modelu."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        if application.state.model is None and auto_load_model:
            loaded_model, metadata = load_production_model(model_package_dir)
            if loaded_model is not None:
                application.state.model = loaded_model
                application.state.model_version = str(metadata.get("model_version", model_version))
        yield

    application = FastAPI(
        title="ASI Bank Loan Default Prediction API",
        version=API_VERSION,
        lifespan=lifespan,
    )
    application.state.model = model
    application.state.model_version = model_version
    application.state.persistence_mode = persistence_mode

    @application.get("/healthz", response_model=HealthResponse, tags=["health"])
    def healthz(request: Request) -> HealthResponse:
        return HealthResponse(
            status="ok",
            model_version=request.app.state.model_version,
            persistence=request.app.state.persistence_mode,
        )

    return application


app = create_app()
