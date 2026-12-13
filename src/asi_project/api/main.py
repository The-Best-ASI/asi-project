"""Aplikacja FastAPI udostępniająca model produkcyjny."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status

from asi_project.api.model_loader import load_production_model
from asi_project.api.predict import run_single_prediction
from asi_project.api.schemas import HealthResponse, PersistenceMode, PredictRequest, PredictResponse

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

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        if application.state.model is None and auto_load_model:
            loaded_model, metadata = load_production_model(model_package_dir)
            if loaded_model is not None:
                application.state.model = loaded_model
                application.state.model_metadata = metadata
                application.state.model_version = str(metadata.get("model_version", model_version))
        yield

    application = FastAPI(
        title="ASI Bank Loan Default Prediction API",
        version=API_VERSION,
        lifespan=lifespan,
    )
    application.state.model = model
    application.state.model_metadata = {}
    application.state.model_version = model_version
    application.state.persistence_mode = persistence_mode

    @application.get("/healthz", response_model=HealthResponse, tags=["health"])
    def healthz(request: Request) -> HealthResponse:
        return HealthResponse(
            status="ok",
            model_version=request.app.state.model_version,
            persistence=request.app.state.persistence_mode,
        )

    @application.post("/predict", response_model=PredictResponse, tags=["prediction"])
    def predict(payload: PredictRequest, request: Request) -> PredictResponse:
        if request.app.state.model is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Model Not Loaded"
            )

        metadata = getattr(request.app.state, "model_metadata", {}) or {}
        return run_single_prediction(
            payload,
            model=request.app.state.model,
            model_version=request.app.state.model_version,
            feature_columns=metadata.get("features"),
        )

    return application


app = create_app()
