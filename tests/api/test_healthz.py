from unittest.mock import patch

from fastapi.testclient import TestClient

from asi_project.api.main import app, create_app


def test_healthz_returns_default_status() -> None:
    app = create_app(auto_load_model=False)
    with TestClient(app) as client:
        response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_version": "not-loaded",
        "persistence": "disabled",
    }


def test_healthz_reflects_injected_state() -> None:
    app = create_app(model_version="1.0.0", persistence_mode="sql", auto_load_model=False)
    with TestClient(app) as client:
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
        "persistence": "disabled",
    }
