from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from asi_project.api import model_loader
from asi_project.api.main import create_app
from asi_project.api.schemas import PredictRequest
from asi_project.config import get_contract, load_project_config
from asi_project.data import filter_training_rows, make_xy, normalize_input
from asi_project.metrics import compute_metrics
from asi_project.model import build_baseline_pipeline
from asi_project.model_package import build_metadata, save_model_package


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


def test_predict_request_validates_contract() -> None:
    payload = {
        "Current Loan Amount": 250000.0,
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
        "Home Ownership": "Home Mortgage",
        "Purpose": "Debt Consolidation",
    }
    req = PredictRequest.model_validate(payload)
    dumped = req.model_dump(by_alias=True)
    assert dumped["Current Loan Amount"] == 250000.0
    assert dumped["Term"] == "Short Term"

    with pytest.raises(ValidationError):
        PredictRequest.model_validate({"Current Loan Amount": "not-a-number"})


def test_model_loads_once_at_startup(repo_root: Path, tmp_path: Path) -> None:
    pkg_dir = _build_test_package(repo_root, tmp_path / "pkg")
    app = create_app(model_package_dir=pkg_dir)

    with patch(
        "asi_project.api.model_loader.load_model_package",
        wraps=model_loader.load_model_package,
    ) as spy_load:
        with TestClient(app) as client:
            res1 = client.get("/healthz")
            res2 = client.get("/healthz")

    assert spy_load.call_count == 1
    assert app.state.model is not None
    assert res1.status_code == 200
    assert res2.json()["model_version"] == "1.0.0-test"
