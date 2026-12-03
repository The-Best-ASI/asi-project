"""Smoke test modelu produkcyjnego, czysty proces poza treningiem.

Użycie:
    python scripts/smoke_model.py
    python scripts/smoke_model.py --artifact the-best-asi/wb-baseline/model-package:production
    python scripts/smoke_model.py --package-dir data/06_models/production_package
"""

import argparse
import os
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from asi_project.config import find_repo_root, get_contract, load_project_config
from asi_project.data import normalize_column_names, normalize_input
from asi_project.model_package import download_model_package_artifact, load_model_package

N_ROWS = 5


def default_artifact_ref(root: Path) -> str:
    """Buduje domyślną referencję artefaktu `:production` z env lub parameters.yml."""
    if env_ref := os.environ.get("WANDB_MODEL_ARTIFACT", "").strip():
        return env_ref

    params = yaml.safe_load((root / "conf/base/parameters.yml").read_text(encoding="utf-8")) or {}
    wb = params.get("wandb", {})
    prod = params.get("production_model", {})

    entity = os.environ.get("WANDB_ENTITY") or wb.get("entity")
    project = os.environ.get("WANDB_PROJECT") or wb.get("project")
    name = prod.get("artifact_name", "model-package")
    alias = prod.get("artifact_alias", "production")

    prefix = "/".join(p for p in (entity, project) if p)
    return f"{prefix}/{name}:{alias}" if prefix else f"{name}:{alias}"


def validate_predictions(preds: Any, probs: Any | None, n_rows: int) -> None:
    """Waliduje kształt, brak NaN, etykiety binarne {0, 1} i rozkład prawdopodobieństw."""
    arr = np.asarray(preds)
    if arr.shape != (n_rows,):
        raise ValueError(f"predictions: oczekiwano kształtu {(n_rows,)}, otrzymano {arr.shape}.")
    if pd.isna(arr).any() or not set(arr.tolist()).issubset({0, 1}):
        raise ValueError(
            f"predictions: oczekiwano binarnych etykiet {{0, 1}}, otrzymano {arr.tolist()}."
        )

    if probs is not None:
        p = np.asarray(probs, dtype=float)
        if p.shape != (n_rows, 2):
            raise ValueError(
                f"probabilities: oczekiwano kształtu {(n_rows, 2)}, otrzymano {p.shape}."
            )
        if not np.isfinite(p).all() or (p < 0.0).any() or (p > 1.0).any():
            raise ValueError("probabilities: wartości spoza [0, 1] lub NaN/Inf.")
        if not np.allclose(p.sum(axis=1), 1.0, atol=1e-4):
            raise ValueError("probabilities: wiersze nie sumują się do 1.")


def run_smoke_test(
    artifact_ref: str | None = None,
    package_dir: Path | str | None = None,
    n_rows: int = N_ROWS,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Pobiera pakiet (lub czyta lokalny), robi predykcję i waliduje schemat."""
    root = repo_root or find_repo_root()
    config = load_project_config(root)
    contract = get_contract(config)

    with ExitStack() as stack:
        if package_dir is not None:
            resolved_dir = Path(package_dir)
            source = str(package_dir)
        else:
            source = artifact_ref or default_artifact_ref(root)
            tmp = stack.enter_context(tempfile.TemporaryDirectory(prefix="asi_smoke_"))
            resolved_dir = download_model_package_artifact(source, target_dir=tmp)

        model, metadata = load_model_package(resolved_dir, contract=contract)

        df = normalize_input(normalize_column_names(pd.read_csv(config.ci_sample_path)))
        X = df[list(metadata["features"])].head(n_rows).reset_index(drop=True)
        if len(X) < n_rows:
            raise ValueError(
                f"Za mało wierszy w {config.ci_sample_path}: jest {len(X)}, wymagane {n_rows}."
            )

        preds = model.predict(X)
        probs = model.predict_proba(X) if hasattr(model, "predict_proba") else None
        validate_predictions(preds, probs, n_rows)

        pos_probs = None
        if probs is not None:
            col = (
                probs[1]
                if isinstance(probs, pd.DataFrame) and 1 in probs.columns
                else np.asarray(probs)[:, -1]
            )
            pos_probs = [round(float(v), 6) for v in np.asarray(col)]

        return {
            "source": source,
            "model_name": metadata.get("model_name"),
            "model_version": metadata.get("model_version"),
            "git_sha": (metadata.get("git_sha") or "unknown")[:10],
            "predictions": [int(v) for v in np.asarray(preds)],
            "positive_probabilities": pos_probs,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke test modelu produkcyjnego.")
    parser.add_argument("--artifact", default=None, help="Referencja W&B Artifact.")
    parser.add_argument(
        "--package-dir",
        default=None,
        help="Lokalny katalog pakietu (pomija W&B).",
    )
    args = parser.parse_args(argv)

    res = run_smoke_test(artifact_ref=args.artifact, package_dir=args.package_dir)
    print(f"SMOKE TEST OK ({res['source']})")
    print(f"  model:       {res['model_name']} v{res['model_version']} (git_sha={res['git_sha']})")
    print(f"  predictions: {res['predictions']}")
    if res["positive_probabilities"] is not None:
        print(f"  p(positive): {res['positive_probabilities']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
