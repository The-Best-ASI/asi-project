"""Jednorazowe wczytanie pakietu modelu produkcyjnego"""

import os
from pathlib import Path
from typing import Any

from asi_project.config import find_repo_root, get_contract, load_project_config
from asi_project.model_package import load_model_package

DEFAULT_PACKAGE_REL_PATH = Path("data/06_models/production_package")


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

    default_dir = root / DEFAULT_PACKAGE_REL_PATH
    if not default_dir.exists():
        return None, {}

    return load_model_package(default_dir, contract=contract)
