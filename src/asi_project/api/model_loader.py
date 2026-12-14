"""Jednorazowe wczytanie pakietu modelu produkcyjnego"""

import os
from pathlib import Path
from typing import Any

import yaml

from asi_project.config import find_repo_root, get_contract, load_project_config
from asi_project.model_package import load_model_package

FALLBACK_PACKAGE_REL_PATH = "data/06_models/production_package"


def _default_package_dir(root: Path) -> Path:
    params_path = root / "conf/base/parameters.yml"
    if params_path.is_file():
        params = yaml.safe_load(params_path.read_text(encoding="utf-8")) or {}
        prod = params.get("production_model", {})
        rel_path = prod.get("package_dir") or FALLBACK_PACKAGE_REL_PATH
    else:
        rel_path = FALLBACK_PACKAGE_REL_PATH

    return root / Path(rel_path)


def load_production_model(
    package_dir: Path | str | None = None,
) -> tuple[Any, dict[str, Any]]:

    root = find_repo_root()
    config = load_project_config(root)
    contract = get_contract(config)

    if package_dir is not None:
        return load_model_package(Path(package_dir), contract=contract)

    env_dir = os.environ.get("MODEL_PACKAGE_DIR", "").strip()
    if env_dir:
        return load_model_package(Path(env_dir), contract=contract)

    default_dir = _default_package_dir(root)
    if not default_dir.exists():
        return None, {}

    return load_model_package(default_dir, contract=contract)
