"""Logika przygotowania danych wejściowych i predykcji dla POST /predict."""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from asi_project.api.schemas import PredictRequest, PredictResponse
from asi_project.data import normalize_column_names, normalize_input

DEFAULT_FEATURE_COLUMNS: tuple[str, ...] = (
    "Current Loan Amount",
    "Credit Score",
    "Annual Income",
    "Monthly Debt",
    "Years of Credit History",
    "Months since last delinquent",
    "Number of Open Accounts",
    "Number of Credit Problems",
    "Current Credit Balance",
    "Maximum Open Credit",
    "Bankruptcies",
    "Tax Liens",
    "Term",
    "Years in current job",
    "Home Ownership",
    "Purpose",
)


def run_single_prediction(
    payload: PredictRequest,
    *,
    model: Any,
    model_version: str,
    feature_columns: Sequence[str] | None = None,
) -> PredictResponse:

    raw_df = pd.DataFrame([payload.model_dump(by_alias=True)])
    clean_df = normalize_input(normalize_column_names(raw_df))

    cols = list(feature_columns) if feature_columns else list(DEFAULT_FEATURE_COLUMNS)
    X = clean_df[cols]

    preds = model.predict(X)
    prediction = int(np.asarray(preds)[0])

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)
        if isinstance(probs, pd.DataFrame) and 1 in probs.columns:
            pos_prob = float(probs[1].iloc[0])
        else:
            pos_prob = float(np.asarray(probs)[0, -1])
    else:
        pos_prob = float(prediction)

    return PredictResponse(
        prediction=prediction,
        positive_probability=round(pos_prob, 6),
        model_version=model_version,
    )
