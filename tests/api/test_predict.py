"""Testy endpointu POST /predict oraz normalizacji wejścia."""

from pathlib import Path
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from asi_project.api import predict as predict_module
from asi_project.api.main import create_app
from asi_project.config import get_contract, load_project_config
from asi_project.data import filter_training_rows, make_xy, normalize_input
from asi_project.metrics import compute_metrics
from asi_project.model import build_baseline_pipeline
from asi_project.model_package import build_metadata, save_model_package

SAMPLE_PAYLOAD = {
    "Current Loan Amount": 99999999.0,
    "Credit Score": 720.0,
    "Annual Income": 85000.0,
    "Monthly Debt": 1200.0,
    "Years of Credit History": 14.5,
    "Months since last delinquent": None,
    "Number of Open Accounts": 8,
    "Number of Credit Problems": 0,
    "Current Credit Balance": 15000.0,
    "Maximum Open Credit": 40000.0,
    "Bankruptcies": 0,
    "Tax Liens": 0,
    "Term": "Short Term",
    "Years in current job": "5 years",
    "Home Ownership": "HaveMortgage",
    "Purpose": "Debt Consolidation",
}


def _build_test_package(repo_root: Path, pkg_dir: Path) -> Path:
    config = load_project_config(repo_root)
    contract = get_contract(config)
    sample = filter_training_rows(
        normalize_input(pd.read_csv(config.ci_sample_path)),
        contract,
    )
    X, y = make_xy(sample, contract, config.model_features)
    pipeline = build_baseline_pipeline(
        list(config.numeric_features),
        list(config.categorical_features),
    )
    pipeline.fit(X, y)
    metrics = compute_metrics(y, pipeline.predict(X))
    metadata = build_metadata(
        contract=contract,
        config=config,
        metrics=metrics,
        model_type="sklearn",
        model_version="1.0.0-test",
        features=config.model_features,
        git_sha="deadbeef1234",
        data_fingerprint="a" * 64,
    )
    return save_model_package(pipeline, metadata, pkg_dir, contract=contract)


def test_predict_returns_503_when_model_not_loaded() -> None:
    app = create_app(auto_load_model=False)
    with TestClient(app) as client:
        response = client.post("/predict", json=SAMPLE_PAYLOAD)

    assert response.status_code == 503


def test_predict_returns_422_on_invalid_payload() -> None:
    app = create_app(auto_load_model=False)
    with TestClient(app) as client:
        response = client.post("/predict", json={"Current Loan Amount": "invalid"})

    assert response.status_code == 422


def test_predict_normalizes_input_and_returns_prediction(repo_root: Path, tmp_path: Path) -> None:
    pkg_dir = _build_test_package(repo_root, tmp_path / "pkg")
    app = create_app(model_package_dir=pkg_dir)

    with patch(
        "asi_project.api.predict.normalize_input",
        wraps=predict_module.normalize_input,
    ) as spy_normalize:
        with TestClient(app) as client:
            response = client.post("/predict", json=SAMPLE_PAYLOAD)

    assert spy_normalize.call_count == 1
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in {0, 1}
    assert 0.0 <= body["positive_probability"] <= 1.0
    assert body["model_version"] == "1.0.0-test"
