"""Aplikacja FastAPI udostępniająca model produkcyjny."""

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, status

from asi_project.api.auth import require_api_key
from asi_project.api.logging_utils import configure_prediction_logger, log_prediction
from asi_project.api.model_loader import load_production_model
from asi_project.api.predict import run_single_prediction
from asi_project.api.repository import build_repository
from asi_project.api.schemas import HealthResponse, PersistenceMode, PredictRequest, PredictResponse
from asi_project.api.settings import Settings

DEFAULT_MODEL_VERSION = "not-loaded"
API_VERSION = "0.1.0"


def create_app(
    *,
    settings: Settings | None = None,
    model: Any = None,
    model_version: str = DEFAULT_MODEL_VERSION,
    model_package_dir: Path | str | None = None,
    auto_load_model: bool = True,
    persistence_mode: PersistenceMode | None = None,
    api_key: str | None = None,
) -> FastAPI:
    app_settings = settings or Settings()
    resolved_model_package_dir = (
        model_package_dir if model_package_dir is not None else app_settings.model_package_dir
    )
    resolved_persistence_mode = (
        persistence_mode if persistence_mode is not None else app_settings.persistence_mode
    )
    resolved_api_key = api_key if api_key is not None else app_settings.api_key_value

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        if application.state.model is None and auto_load_model:
            loaded_model, metadata = load_production_model(resolved_model_package_dir)
            if loaded_model is not None:
                application.state.model = loaded_model
                application.state.model_metadata = metadata
                application.state.model_version = str(metadata.get("model_version", model_version))

        repository = build_repository(resolved_persistence_mode, app_settings.database_url)
        application.state.repository = repository
        try:
            yield
        finally:
            repository.close()

    configure_prediction_logger()

    application = FastAPI(
        title="ASI Bank Loan Default Prediction API",
        version=API_VERSION,
        lifespan=lifespan,
    )
    application.state.settings = app_settings
    application.state.api_key = resolved_api_key
    application.state.database_url = app_settings.database_url
    application.state.model = model
    application.state.model_metadata = {}
    application.state.model_version = model_version
    application.state.persistence_mode = resolved_persistence_mode

    @application.get("/healthz", response_model=HealthResponse, tags=["health"])
    def healthz(request: Request) -> HealthResponse:
        return HealthResponse(
            status="ok",
            model_version=request.app.state.model_version,
            persistence=request.app.state.persistence_mode,
        )

    @application.post(
        "/predict",
        response_model=PredictResponse,
        tags=["prediction"],
        dependencies=[Depends(require_api_key)],
    )
    def predict(payload: PredictRequest, request: Request) -> PredictResponse:
        if request.app.state.model is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Model Not Loaded"
            )

        started = time.perf_counter()
        metadata = getattr(request.app.state, "model_metadata", {}) or {}
        result = run_single_prediction(
            payload,
            model=request.app.state.model,
            model_version=request.app.state.model_version,
            feature_columns=metadata.get("features"),
        )
        request.app.state.repository.save(payload.model_dump(by_alias=True), result)
        log_prediction(
            prediction=result.prediction,
            positive_probability=result.positive_probability,
            model_version=result.model_version,
            persistence=request.app.state.persistence_mode,
            latency_ms=(time.perf_counter() - started) * 1000,
        )
        return result

    return application


app = create_app()
