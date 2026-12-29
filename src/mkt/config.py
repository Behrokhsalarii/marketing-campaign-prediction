"""Configuration, seed registry and environment metadata."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def load_config(path: str | Path = "config/config.yaml") -> dict[str, Any]:
    with Path(path).open() as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError("Config must be a mapping")
    if int(os.environ.get("PYTHONHASHSEED", "0")) != int(data["python_hash_seed"]):
        raise ValueError("Set PYTHONHASHSEED to the configured seed before starting Python")
    return data


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"


def versions() -> dict[str, str]:
    names = ["numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn", "xgboost", "lightgbm", "shap", "matplotlib", "joblib", "fastapi", "pydantic", "PyYAML"]
    return {"python": platform.python_version(), **{n: importlib.metadata.version(n) for n in names}}
