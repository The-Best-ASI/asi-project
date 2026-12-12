from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from asi_project.api import model_loader
from asi_project.api.main import create_app
from asi_project.api.schemas import PredictRequest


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


def test_model_loads_once_at_startup(model_package_dir: Path) -> None:
    app = create_app(model_package_dir=model_package_dir)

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
