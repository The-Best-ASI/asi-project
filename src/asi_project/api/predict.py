"""Logika przygotowania danych wejściowych i predykcji dla POST /predict."""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from asi_project.api.schemas import PredictRequest, PredictResponse
from asi_project.config import find_repo_root, load_project_config
from asi_project.data import normalize_column_names, normalize_input


def _default_feature_columns() -> list[str]:
    config = load_project_config(find_repo_root())
    return list(config.model_features)


def run_single_prediction(
    payload: PredictRequest,
    *,
    model: Any,
    model_version: str,
    feature_columns: Sequence[str] | None = None,
) -> PredictResponse:
    """Normalizuje pojedynczy rekord przez normalize_input i zwraca predykcję."""
    raw_df = pd.DataFrame([payload.model_dump(by_alias=True)])
    clean_df = normalize_input(normalize_column_names(raw_df))

    cols = list(feature_columns) if feature_columns else _default_feature_columns()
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
