"""Testy zapisu predykcji przez repository w trybach `sql` i `disabled`."""

import sqlite3
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from asi_project.api.auth import API_KEY_HEADER_NAME
from asi_project.api.main import create_app
from asi_project.api.repository import (
    DisabledPredictionRepository,
    SqlPredictionRepository,
    build_repository,
)
from asi_project.api.schemas import PersistenceMode
from asi_project.api.settings import Settings

API_KEY = "test-key"
HEADERS = {API_KEY_HEADER_NAME: API_KEY}


def make_app(model_package_dir: Path, mode: PersistenceMode, db_path: Path) -> Any:
    settings = Settings(
        _env_file=None,
        api_key=API_KEY,
        persistence_mode=mode,
        database_url=f"sqlite:///{db_path}",
        model_package_dir=model_package_dir,
    )
    return create_app(settings=settings)


def read_rows(db_path: Path) -> list[tuple[Any, ...]]:
    with sqlite3.connect(db_path) as conn:
        return conn.execute(
            "SELECT payload, prediction, positive_probability, model_version "
            "FROM predictions ORDER BY id"
        ).fetchall()


@pytest.mark.parametrize(
    ("mode", "expected_class"),
    [("sql", SqlPredictionRepository), ("disabled", DisabledPredictionRepository)],
)
def test_build_repository_selects_implementation(
    mode: PersistenceMode, expected_class: type, tmp_path: Path
) -> None:
    repository = build_repository(mode, f"sqlite:///{tmp_path / 'test.db'}")
    try:
        assert isinstance(repository, expected_class)
    finally:
        repository.close()


def test_sql_mode_saves_prediction(
    model_package_dir: Path, sample_payload: dict[str, Any], tmp_path: Path
) -> None:
    db_path = tmp_path / "predictions.db"
    with TestClient(make_app(model_package_dir, "sql", db_path)) as client:
        response = client.post("/predict", json=sample_payload, headers=HEADERS)

    assert response.status_code == 200
    body = response.json()
    rows = read_rows(db_path)
    assert len(rows) == 1

    payload_json, prediction, probability, model_version = rows[0]
    assert prediction == body["prediction"]
    assert probability == pytest.approx(body["positive_probability"])
    assert model_version == body["model_version"] == "1.0.0-test"
    assert '"Credit Score": 720.0' in payload_json


def test_sql_mode_does_not_save_rejected_requests(
    model_package_dir: Path, sample_payload: dict[str, Any], tmp_path: Path
) -> None:
    db_path = tmp_path / "predictions.db"
    with TestClient(make_app(model_package_dir, "sql", db_path)) as client:
        missing_key = client.post("/predict", json=sample_payload)
        wrong_key = client.post(
            "/predict", json=sample_payload, headers={API_KEY_HEADER_NAME: "wrong"}
        )
        invalid_payload = client.post(
            "/predict", json={"Current Loan Amount": "abc"}, headers=HEADERS
        )

    assert missing_key.status_code == 401
    assert wrong_key.status_code == 401
    assert invalid_payload.status_code == 422
    assert read_rows(db_path) == []


def test_sql_mode_keeps_records_after_restart(
    model_package_dir: Path, sample_payload: dict[str, Any], tmp_path: Path
) -> None:
    db_path = tmp_path / "predictions.db"
    for _ in range(2):
        with TestClient(make_app(model_package_dir, "sql", db_path)) as client:
            response = client.post("/predict", json=sample_payload, headers=HEADERS)
            assert response.status_code == 200

    assert len(read_rows(db_path)) == 2


def test_disabled_mode_predicts_without_saving(
    model_package_dir: Path, sample_payload: dict[str, Any], tmp_path: Path
) -> None:
    db_path = tmp_path / "predictions.db"
    with TestClient(make_app(model_package_dir, "disabled", db_path)) as client:
        health = client.get("/healthz")
        response = client.post("/predict", json=sample_payload, headers=HEADERS)

    assert health.json()["persistence"] == "disabled"
    assert response.status_code == 200
    assert response.json()["prediction"] in {0, 1}
    assert not db_path.exists()
