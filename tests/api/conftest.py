"""Wspólne fikstury dla testów API."""

from pathlib import Path

import pandas as pd
import pytest

from asi_project.config import get_contract, load_project_config
from asi_project.data import filter_training_rows, make_xy, normalize_input
from asi_project.metrics import compute_metrics
from asi_project.model import build_baseline_pipeline
from asi_project.model_package import build_metadata, save_model_package


@pytest.fixture
def model_package_dir(repo_root: Path, tmp_path: Path) -> Path:
    """Buduje tymczasowy pakiet modelu sklearn do testów API."""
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
    return save_model_package(pipeline, metadata, tmp_path / "pkg", contract=contract)
