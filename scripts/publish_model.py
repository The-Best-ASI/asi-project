"""Buduje pakiet modelu produkcyjnego i publikuje go w W&B jako Artifact.

Użycie:
    python scripts/publish_model.py                  # publikuje z aliasem production
    python scripts/publish_model.py --no-production  # publikuje bez aliasu production
    python scripts/publish_model.py --local-only     # tylko buduje i waliduje lokalnie
"""

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml

from asi_project.config import (
    DatasetContract,
    ProjectConfig,
    find_repo_root,
    get_contract,
    load_project_config,
)
from asi_project.model_package import (
    build_metadata,
    log_model_package_artifact,
    save_model_package,
    validate_package_dir,
)


def check_metrics(metrics: dict[str, Any]) -> None:
    """Odrzuca pustą macierz pomyłek i model przewidujący wyłącznie jedną klasę."""
    matrix = metrics.get("confusion_matrix")
    if not isinstance(matrix, dict):
        return
    tn, fp, fn, tp = (int(matrix.get(k, 0)) for k in ("tn", "fp", "fn", "tp"))
    if tn + fp + fn + tp == 0:
        raise ValueError("Pusta macierz pomyłek w raporcie metryk.")
    if tn + fn == 0 or tp + fp == 0:
        raise ValueError(
            "Model przewiduje tylko jedną klasę. Sprawdź `eval_metric: f1` i powtórz `kedro run`."
        )


def build_package(
    root: Path,
    params: dict[str, Any],
    config: ProjectConfig,
    contract: DatasetContract,
) -> tuple[Path, dict[str, Any]]:
    """Buduje i waliduje pakiet modelu AutoGluon na podstawie conf/base/parameters.yml."""
    prod = params.get("production_model", {})
    name = str(prod.get("name", "ag_strong_deployment"))
    version = str(prod.get("model_version", "1.0.0"))
    package_dir = root / prod.get("package_dir", "data/06_models/production_package")
    save_root = params.get("autogluon", {}).get("save_path", "data/06_models/autogluon")

    model_path = root / save_root / name
    report_path = root / "data/08_reporting/autogluon_report.json"
    if not model_path.exists():
        raise FileNotFoundError(f"Brak modelu: {model_path}. Uruchom `kedro run`.")
    if not report_path.is_file():
        raise FileNotFoundError(f"Brak raportu: {report_path}. Uruchom `kedro run`.")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    if name not in report:
        raise KeyError(f"Brak wpisu {name!r} w {report_path}. Dostępne: {sorted(report)}.")

    entry = report[name]
    metrics = entry["ml_metrics"]
    check_metrics(metrics)

    metadata = build_metadata(
        contract=contract,
        config=config,
        metrics=metrics,
        model_type="autogluon",
        model_version=version,
        features=config.model_features,
    )
    metadata["model_name"] = name
    for src_key, dst_key in (
        ("best_model", "best_model"),
        ("wandb_run_id", "source_wandb_run_id"),
        ("system_metrics", "system_metrics"),
    ):
        if entry.get(src_key):
            metadata[dst_key] = entry[src_key]

    model_ref = SimpleNamespace(path=str(model_path))
    saved_dir = save_model_package(model_ref, metadata, package_dir, contract=contract)
    return saved_dir, validate_package_dir(saved_dir, contract=contract)


def publish_to_wandb(
    package_dir: Path,
    metadata: dict[str, Any],
    params: dict[str, Any],
    aliases: tuple[str, ...],
) -> Any:
    """Publikuje gotowy pakiet modelu jako W&B Artifact."""
    import wandb

    prod = params.get("production_model", {})
    wb = params.get("wandb", {})
    artifact_name = str(prod.get("artifact_name", "model-package"))
    meta_keys = ("model_name", "model_type", "model_version", "git_sha", "data_fingerprint")

    with wandb.init(
        project=os.environ.get("WANDB_PROJECT") or wb.get("project"),
        entity=os.environ.get("WANDB_ENTITY") or wb.get("entity"),
        job_type="model-packaging",
        name=f"publish-{metadata.get('model_name')}",
        tags=["model-packaging", *aliases],
        config={
            "artifact_name": artifact_name,
            "aliases": list(aliases),
            **{k: metadata.get(k) for k in meta_keys},
        },
    ) as run:
        logged = log_model_package_artifact(
            package_dir,
            artifact_name=artifact_name,
            aliases=aliases,
            run=run,
        )
        if hasattr(logged, "wait"):
            logged.wait()
        qualified = getattr(logged, "qualified_name", artifact_name)
        print(f"W&B Artifact opublikowany: {qualified} (aliases={list(aliases)})")
        return logged


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Buduje i publikuje pakiet modelu w W&B.")
    parser.add_argument(
        "--no-production",
        action="store_true",
        help="Publikuje artefakt bez aliasu produkcyjnego.",
    )
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Tylko buduje i waliduje pakiet lokalnie.",
    )
    args = parser.parse_args(argv)

    root = find_repo_root()
    params = yaml.safe_load((root / "conf/base/parameters.yml").read_text(encoding="utf-8")) or {}
    config = load_project_config(root)
    contract = get_contract(config)

    package_dir, metadata = build_package(root, params, config, contract)
    sha = (metadata.get("git_sha") or "unknown")[:10]
    print(f"Pakiet zapisany: {package_dir} (model={metadata.get('model_name')}, git_sha={sha})")

    if not args.local_only:
        alias = str(params.get("production_model", {}).get("artifact_alias", "production"))
        aliases = () if args.no_production else (alias,)
        publish_to_wandb(package_dir, metadata, params, aliases)

    return 0


if __name__ == "__main__":
    sys.exit(main())
