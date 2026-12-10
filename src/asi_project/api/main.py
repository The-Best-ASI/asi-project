"""Aplikacja FastAPI"""

from fastapi import FastAPI, Request

from asi_project.api.schemas import HealthResponse, PersistenceMode

DEFAULT_MODEL_VERSION = "not-loaded"
DEFAULT_PERSISTENCE_MODE: PersistenceMode = "disabled"
API_VERSION = "0.1.0"


def create_app(
    *,
    model_version: str = DEFAULT_MODEL_VERSION,
    persistence_mode: PersistenceMode = DEFAULT_PERSISTENCE_MODE,
) -> FastAPI:
    application = FastAPI(
        title="ASI Bank Loan Default Prediction API",
        version=API_VERSION,
    )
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
