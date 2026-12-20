from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from asi_project.api.main import app, create_app
from asi_project.api.settings import Settings


def test_healthz_returns_default_status(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PERSISTENCE_MODE", raising=False)
    app_instance = create_app(settings=Settings(_env_file=None), auto_load_model=False)
    with TestClient(app_instance) as client:
        response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_version": "not-loaded",
        "persistence": "disabled",
    }


def test_healthz_reflects_injected_state(tmp_path: Path) -> None:
    database_url = f"sqlite:///{tmp_path / 'predictions.db'}"
    app_instance = create_app(
        settings=Settings(_env_file=None, database_url=database_url),
        model_version="1.0.0",
        persistence_mode="sql",
        auto_load_model=False,
    )
    with TestClient(app_instance) as client:
        response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_version": "1.0.0",
        "persistence": "sql",
    }


def test_exported_app_healthz() -> None:
    with (
        patch("asi_project.api.main.load_production_model", return_value=(None, {})),
        TestClient(app) as client,
    ):
        response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_version": "not-loaded",
        "persistence": app.state.persistence_mode,
    }
