"""Testy logu JSON: jedna linia na predykcję, bez sekretów i danych klienta."""

import io
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from asi_project.api.auth import API_KEY_HEADER_NAME
from asi_project.api.logging_utils import (
    PREDICTION_LOGGER_NAME,
    JsonFormatter,
    configure_prediction_logger,
    find_json_handler,
)
from asi_project.api.main import create_app
from asi_project.api.settings import Settings

API_KEY = "super-secret-test-key"
HEADERS = {API_KEY_HEADER_NAME: API_KEY}


@pytest.fixture
def log_stream() -> Iterator[io.StringIO]:
    """Przekierowuje handler JSON z stdout do bufora na czas testu."""
    handler = find_json_handler(configure_prediction_logger())
    assert isinstance(handler, logging.StreamHandler)
    buffer = io.StringIO()
    previous = handler.setStream(buffer)
    try:
        yield buffer
    finally:
        if previous is not None:
            handler.setStream(previous)


@pytest.fixture
def client(model_package_dir: Path, tmp_path: Path) -> Iterator[TestClient]:
    settings = Settings(
        _env_file=None,
        api_key=API_KEY,
        persistence_mode="sql",
        database_url=f"sqlite:///{tmp_path / 'predictions.db'}",
        model_package_dir=model_package_dir,
    )
    with TestClient(create_app(settings=settings)) as test_client:
        yield test_client


def log_lines(buffer: io.StringIO) -> list[str]:
    return [line for line in buffer.getvalue().splitlines() if line.strip()]


def test_each_prediction_writes_one_json_line(
    client: TestClient, log_stream: io.StringIO, sample_payload: dict[str, Any]
) -> None:
    responses = [client.post("/predict", json=sample_payload, headers=HEADERS) for _ in range(2)]

    assert all(r.status_code == 200 for r in responses)
    lines = log_lines(log_stream)
    assert len(lines) == 2

    entry = json.loads(lines[0])
    body = responses[0].json()
    assert entry["event"] == "prediction"
    assert entry["severity"] == "INFO"
    assert entry["prediction"] == body["prediction"]
    assert entry["positive_probability"] == body["positive_probability"]
    assert entry["model_version"] == body["model_version"]
    assert entry["persistence"] == "sql"
    assert entry["latency_ms"] >= 0
    assert "timestamp" in entry


def test_prediction_log_has_no_secrets_or_payload(
    client: TestClient, log_stream: io.StringIO, sample_payload: dict[str, Any]
) -> None:
    response = client.post("/predict", json=sample_payload, headers=HEADERS)

    assert response.status_code == 200
    output = log_stream.getvalue()
    assert API_KEY not in output
    assert API_KEY_HEADER_NAME not in output
    assert sample_payload["Purpose"] not in output
    assert "Annual Income" not in output


def test_rejected_requests_are_not_logged_as_predictions(
    client: TestClient, log_stream: io.StringIO, sample_payload: dict[str, Any]
) -> None:
    assert client.post("/predict", json=sample_payload).status_code == 401
    bad_key = {API_KEY_HEADER_NAME: "wrong"}
    assert client.post("/predict", json=sample_payload, headers=bad_key).status_code == 401
    assert client.post("/predict", json={}, headers=HEADERS).status_code == 422

    assert log_lines(log_stream) == []


def test_configure_prediction_logger_does_not_duplicate_handlers() -> None:
    for _ in range(3):
        logger = configure_prediction_logger()

    assert logger.name == PREDICTION_LOGGER_NAME
    assert sum(find_json_handler(logger) is h for h in logger.handlers) == 1
    assert len(logger.handlers) == 1


def test_json_formatter_produces_single_line() -> None:
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="multi\nline",
        args=None,
        exc_info=None,
    )
    record.json_fields = {"value": 1}

    line = JsonFormatter().format(record)

    assert "\n" not in line
    assert json.loads(line)["value"] == 1
