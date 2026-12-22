"""Testy konfiguracji (pydantic-settings), .env.example oraz autoryzacji API_KEY."""

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from asi_project.api.auth import API_KEY_HEADER_NAME
from asi_project.api.main import create_app
from asi_project.api.settings import DEFAULT_DATABASE_URL, DEFAULT_PORT, Settings


def test_settings_defaults_without_env_file(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("API_KEY", "PERSISTENCE_MODE", "DATABASE_URL", "MODEL_PACKAGE_DIR", "PORT"):
        monkeypatch.delenv(var, raising=False)

    settings = Settings(_env_file=None)

    assert settings.api_key is None
    assert settings.api_key_value == ""
    assert settings.persistence_mode == "disabled"
    assert settings.database_url == DEFAULT_DATABASE_URL
    assert settings.model_package_dir is None
    assert settings.port == DEFAULT_PORT


def test_settings_reads_from_env_vars(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    model_dir = tmp_path / "model_pkg"
    monkeypatch.setenv("API_KEY", "super-secret-token")
    monkeypatch.setenv("PERSISTENCE_MODE", "sql")
    monkeypatch.setenv("DATABASE_URL", "sqlite:///./tmp/test.db")
    monkeypatch.setenv("MODEL_PACKAGE_DIR", str(model_dir))
    monkeypatch.setenv("PORT", "9000")

    settings = Settings(_env_file=None)

    assert settings.api_key_value == "super-secret-token"
    assert "super-secret-token" not in repr(settings)
    assert settings.persistence_mode == "sql"
    assert settings.database_url == "sqlite:///./tmp/test.db"
    assert settings.model_package_dir == model_dir
    assert settings.port == 9000


def test_settings_reads_from_dotenv_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    for var in ("API_KEY", "PERSISTENCE_MODE", "DATABASE_URL", "MODEL_PACKAGE_DIR", "PORT"):
        monkeypatch.delenv(var, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "API_KEY=dotenv-token-123",
                "PERSISTENCE_MODE=sql",
                "DATABASE_URL=sqlite:///./local.db",
                "MODEL_PACKAGE_DIR=",
                "PORT=8080",
            ]
        ),
        encoding="utf-8",
    )

    settings = Settings(_env_file=env_file)

    assert settings.api_key_value == "dotenv-token-123"
    assert settings.persistence_mode == "sql"
    assert settings.database_url == "sqlite:///./local.db"
    assert settings.model_package_dir is None
    assert settings.port == 8080


def test_settings_rejects_invalid_persistence_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PERSISTENCE_MODE", "invalid-mode")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_env_example_exists_and_contains_expected_keys(repo_root: Path) -> None:
    env_example = repo_root / ".env.example"
    assert env_example.is_file()

    entries: dict[str, str] = {}
    for raw_line in env_example.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        assert sep == "="
        entries[key.strip()] = value.strip()

    expected_keys = {
        "API_KEY",
        "PERSISTENCE_MODE",
        "DATABASE_URL",
        "MODEL_PACKAGE_DIR",
        "PORT",
    }
    assert expected_keys.issubset(entries.keys())
    assert entries["PERSISTENCE_MODE"] in {"sql", "disabled"}
    assert "change-me" in entries["API_KEY"].lower() or entries["API_KEY"] == ""


def test_create_app_uses_settings(
    model_package_dir: Path,
    sample_payload: dict[str, Any],
    tmp_path: Path,
) -> None:
    database_url = f"sqlite:///{tmp_path / 'custom.db'}"
    settings = Settings(
        _env_file=None,
        api_key="cfg-token",
        persistence_mode="sql",
        database_url=database_url,
        model_package_dir=model_package_dir,
    )
    app = create_app(settings=settings)

    with TestClient(app) as client:
        health = client.get("/healthz")
        predict = client.post(
            "/predict",
            json=sample_payload,
            headers={API_KEY_HEADER_NAME: "cfg-token"},
        )

    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "model_version": "1.0.0-test",
        "persistence": "sql",
    }
    assert app.state.database_url == database_url
    assert predict.status_code == 200


def test_predict_returns_401_without_api_key(
    model_package_dir: Path,
    sample_payload: dict[str, Any],
) -> None:
    app = create_app(model_package_dir=model_package_dir, api_key="valid-secret")
    with TestClient(app) as client:
        response = client.post("/predict", json=sample_payload)

    assert response.status_code == 401
    assert "valid-secret" not in response.text


def test_predict_returns_401_with_wrong_api_key(
    model_package_dir: Path,
    sample_payload: dict[str, Any],
) -> None:
    app = create_app(model_package_dir=model_package_dir, api_key="valid-secret")
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json=sample_payload,
            headers={API_KEY_HEADER_NAME: "wrong-secret"},
        )

    assert response.status_code == 401
    assert "valid-secret" not in response.text
    assert "wrong-secret" not in response.text


def test_predict_returns_401_when_server_api_key_not_configured(
    model_package_dir: Path,
    sample_payload: dict[str, Any],
) -> None:
    app = create_app(
        settings=Settings(_env_file=None),
        model_package_dir=model_package_dir,
        api_key="",
    )
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json=sample_payload,
            headers={API_KEY_HEADER_NAME: "anything"},
        )

    assert response.status_code == 401


def test_predict_succeeds_with_valid_api_key(
    model_package_dir: Path,
    sample_payload: dict[str, Any],
) -> None:
    app = create_app(model_package_dir=model_package_dir, api_key="valid-secret")
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json=sample_payload,
            headers={API_KEY_HEADER_NAME: "valid-secret"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in {0, 1}
    assert body["model_version"] == "1.0.0-test"


def test_healthz_does_not_require_api_key() -> None:
    app = create_app(
        settings=Settings(_env_file=None),
        auto_load_model=False,
        api_key="valid-secret",
    )
    with TestClient(app) as client:
        response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
