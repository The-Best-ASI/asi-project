"""Ustrukturyzowane logi JSON usługi predykcji: jedna linia na predykcję, bez sekretów."""

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

PREDICTION_LOGGER_NAME = "asi_project.api.predictions"
_JSON_HANDLER_FLAG = "_asi_json_handler"


class JsonFormatter(logging.Formatter):
    """Zamienia rekord logu w jedną linię JSON (pola `severity` i `message` czyta Cloud Logging)."""

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "severity": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            **getattr(record, "json_fields", {}),
        }
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False, default=str)


def find_json_handler(logger: logging.Logger) -> logging.Handler | None:
    return next((h for h in logger.handlers if getattr(h, _JSON_HANDLER_FLAG, False)), None)


def configure_prediction_logger() -> logging.Logger:
    """Podpina handler JSON na stdout; wielokrotne wywołanie nie dubluje linii."""
    logger = logging.getLogger(PREDICTION_LOGGER_NAME)
    if find_json_handler(logger) is None:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        setattr(handler, _JSON_HANDLER_FLAG, True)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


def log_prediction(
    *,
    prediction: int,
    positive_probability: float,
    model_version: str,
    persistence: str,
    latency_ms: float,
) -> None:
    """Loguje wynik predykcji. Celowo bez payloadu i nagłówków (API_KEY)."""
    logging.getLogger(PREDICTION_LOGGER_NAME).info(
        "prediction",
        extra={
            "json_fields": {
                "event": "prediction",
                "model_version": model_version,
                "prediction": prediction,
                "positive_probability": positive_probability,
                "persistence": persistence,
                "latency_ms": round(latency_ms, 2),
            }
        },
    )
