"""Testy offline publikacji pakietu modelu i smoke testu"""

import importlib.util
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from asi_project.config import get_contract, load_project_config
from asi_project.data import filter_training_rows, make_xy, normalize_input
from asi_project.metrics import compute_metrics
from asi_project.model import build_baseline_pipeline
from asi_project.model_package import (
    METADATA_FILENAME,
    MODEL_FILENAME,
    build_metadata,
    save_model_package,
    validate_package_dir,
)


def _load_script(repo_root: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, repo_root / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_sample_package(repo_root: Path, package_dir: Path) -> Path:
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
    metadata["model_name"] = "test-baseline"
    return save_model_package(pipeline, metadata, package_dir, contract=contract)


def test_default_artifact_ref_uses_parameters_and_env(repo_root, monkeypatch):
    smoke = _load_script(repo_root, "smoke_model")
    monkeypatch.delenv("WANDB_MODEL_ARTIFACT", raising=False)
    monkeypatch.delenv("WANDB_ENTITY", raising=False)
    monkeypatch.delenv("WANDB_PROJECT", raising=False)

    assert smoke.default_artifact_ref(repo_root) == (
        "the-best-asi/wb-baseline/model-package:production"
    )

    monkeypatch.setenv("WANDB_MODEL_ARTIFACT", "custom/proj/pkg:production")
    assert smoke.default_artifact_ref(repo_root) == "custom/proj/pkg:production"


def test_validate_predictions_accepts_numpy_and_pandas(repo_root):
    smoke = _load_script(repo_root, "smoke_model")

    np_preds = np.array([0, 1, 0, 1, 0])
    np_probs = np.array([[0.8, 0.2], [0.3, 0.7], [0.9, 0.1], [0.4, 0.6], [0.7, 0.3]])
    smoke.validate_predictions(np_preds, np_probs, n_rows=5)

    ag_preds = pd.Series([0, 1, 1, 0, 1], name="Loan Status")
    ag_probs = pd.DataFrame({0: [0.6, 0.2, 0.4, 0.9, 0.1], 1: [0.4, 0.8, 0.6, 0.1, 0.9]})
    smoke.validate_predictions(ag_preds, ag_probs, n_rows=5)


def test_validate_predictions_rejects_broken_outputs(repo_root):
    smoke = _load_script(repo_root, "smoke_model")

    with pytest.raises(ValueError, match="kształtu"):
        smoke.validate_predictions([0, 1], None, n_rows=5)
    with pytest.raises(ValueError, match="binarnych"):
        smoke.validate_predictions([0, 1, np.nan, 0, 1], None, n_rows=5)
    with pytest.raises(ValueError, match="binarnych"):
        smoke.validate_predictions([0, 2, 1, 0, 1], None, n_rows=5)

    bad_probs = np.array([[0.8, 0.5], [0.3, 0.7], [0.9, 0.1], [0.4, 0.6], [0.7, 0.3]])
    with pytest.raises(ValueError, match="sumują"):
        smoke.validate_predictions([0, 1, 0, 1, 0], bad_probs, n_rows=5)


def test_run_smoke_test_with_local_package(repo_root, tmp_path):
    smoke = _load_script(repo_root, "smoke_model")
    pkg_dir = _make_sample_package(repo_root, tmp_path / "pkg")

    result = smoke.run_smoke_test(package_dir=pkg_dir, n_rows=5, repo_root=repo_root)

    assert len(result["predictions"]) == 5
    assert set(result["predictions"]) <= {0, 1}
    assert result["positive_probabilities"] is not None
    assert len(result["positive_probabilities"]) == 5
    assert all(0.0 <= p <= 1.0 for p in result["positive_probabilities"])


def test_run_smoke_test_downloads_production_artifact_via_mock(repo_root, tmp_path):
    smoke = _load_script(repo_root, "smoke_model")
    pkg_dir = _make_sample_package(repo_root, tmp_path / "downloaded_pkg")

    with patch.object(
        smoke,
        "download_model_package_artifact",
        return_value=pkg_dir,
    ) as mock_download:
        result = smoke.run_smoke_test(
            artifact_ref="the-best-asi/wb-baseline/model-package:production",
            n_rows=5,
            repo_root=repo_root,
        )

    mock_download.assert_called_once()
    called_ref = mock_download.call_args.args[0]
    assert called_ref.endswith(":production")
    assert result["source"] == "the-best-asi/wb-baseline/model-package:production"
    assert len(result["predictions"]) == 5


def test_publish_model_builds_autogluon_package_and_blocks_degenerate(repo_root, tmp_path):
    publish = _load_script(repo_root, "publish_model")
    config = load_project_config(repo_root)
    contract = get_contract(config)

    ag_dir = tmp_path / "data/06_models/autogluon/ag_strong_deployment"
    ag_dir.mkdir(parents=True)
    (ag_dir / "predictor.pkl").write_bytes(b"fake-ag-predictor")

    report_path = tmp_path / "data/08_reporting/autogluon_report.json"
    report_path.parent.mkdir(parents=True)
    report_path.write_text(
        json.dumps(
            {
                "ag_strong_deployment": {
                    "ml_metrics": {
                        "accuracy": 0.627,
                        "precision": 0.403,
                        "recall": 0.733,
                        "f1": 0.520,
                        "confusion_matrix": {"tn": 6965, "fp": 4907, "fn": 1211, "tp": 3317},
                    },
                    "system_metrics": {
                        "prediction_time_seconds": 0.102,
                        "artifact_size_mb": 1.56,
                        "load_memory_mb": 209.12,
                    },
                    "best_model": "LightGBM_BAG_L1_FULL",
                    "wandb_run_id": "toai2xyi",
                }
            }
        ),
        encoding="utf-8",
    )

    params = {
        "autogluon": {"save_path": "data/06_models/autogluon"},
        "production_model": {
            "name": "ag_strong_deployment",
            "model_version": "1.0.0",
            "package_dir": "data/06_models/production_package",
        },
    }

    pkg_dir, metadata = publish.build_package(tmp_path, params, config, contract)
    assert (pkg_dir / MODEL_FILENAME / "predictor.pkl").is_file()
    assert (pkg_dir / METADATA_FILENAME).is_file()
    assert metadata["model_name"] == "ag_strong_deployment"
    assert metadata["best_model"] == "LightGBM_BAG_L1_FULL"

    report_path.write_text(
        json.dumps(
            {
                "ag_strong_deployment": {
                    "ml_metrics": {
                        "accuracy": 0.276,
                        "precision": 0.276,
                        "recall": 1.0,
                        "f1": 0.433,
                        "confusion_matrix": {"tn": 0, "fp": 11872, "fn": 0, "tp": 4528},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="eval_metric: f1"):
        publish.build_package(tmp_path, params, config, contract)


def test_publish_to_wandb_sets_production_alias(repo_root, tmp_path):
    publish = _load_script(repo_root, "publish_model")
    pkg_dir = _make_sample_package(repo_root, tmp_path / "pkg_upload")
    metadata = validate_package_dir(pkg_dir)

    logged_artifact = MagicMock()
    logged_artifact.version = "v0"
    logged_artifact.qualified_name = "the-best-asi/wb-baseline/model-package:v0"

    mock_run = MagicMock()
    mock_run.id = "run123"
    mock_run.log_artifact.return_value = logged_artifact

    mock_init_ctx = MagicMock()
    mock_init_ctx.__enter__.return_value = mock_run
    mock_init_ctx.__exit__.return_value = False

    mock_wandb = MagicMock()
    mock_wandb.Artifact.return_value = logged_artifact
    mock_wandb.init.return_value = mock_init_ctx

    params = {
        "wandb": {"entity": "the-best-asi", "project": "wb-baseline"},
        "production_model": {"artifact_name": "model-package"},
    }

    with patch.dict("sys.modules", {"wandb": mock_wandb}):
        result = publish.publish_to_wandb(pkg_dir, metadata, params, aliases=("production",))

    mock_run.log_artifact.assert_called_once()
    _, kwargs = mock_run.log_artifact.call_args
    assert kwargs["aliases"] == ["production"]
    logged_artifact.wait.assert_called_once()
    assert result.version == "v0"
