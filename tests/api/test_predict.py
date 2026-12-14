"""Testy endpointu POST /predict oraz normalizacji wejścia."""

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from asi_project.api import predict as predict_module
from asi_project.api.auth import API_KEY_HEADER_NAME
from asi_project.api.main import create_app

TEST_API_KEY = "test-secret-api-key"
AUTH_HEADERS = {API_KEY_HEADER_NAME: TEST_API_KEY}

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


def test_predict_returns_503_when_model_not_loaded() -> None:
    app = create_app(auto_load_model=False, api_key=TEST_API_KEY)
    with TestClient(app) as client:
        response = client.post("/predict", json=SAMPLE_PAYLOAD, headers=AUTH_HEADERS)

    assert response.status_code == 503


def test_predict_returns_422_on_invalid_payload() -> None:
    app = create_app(auto_load_model=False, api_key=TEST_API_KEY)
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json={"Current Loan Amount": "invalid"},
            headers=AUTH_HEADERS,
        )

    assert response.status_code == 422


def test_predict_normalizes_input_and_returns_prediction(
    model_package_dir: Path,
) -> None:
    app = create_app(model_package_dir=model_package_dir, api_key=TEST_API_KEY)

    with (
        patch(
            "asi_project.api.predict.normalize_input",
            wraps=predict_module.normalize_input,
        ) as spy_normalize,
        TestClient(app) as client,
    ):
        with patch.object(
            app.state.model,
            "predict",
            wraps=app.state.model.predict,
        ) as spy_predict:
            response = client.post("/predict", json=SAMPLE_PAYLOAD, headers=AUTH_HEADERS)

    spy_normalize.assert_called_once()
    spy_predict.assert_called_once()
    passed_df = spy_predict.call_args.args[0]
    assert passed_df["Home Ownership"].iloc[0] == "Home Mortgage"

    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in {0, 1}
    assert 0.0 <= body["positive_probability"] <= 1.0
    assert body["model_version"] == "1.0.0-test"
