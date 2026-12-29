"""Deterministic group-safe test/tuning/CV splits."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from mkt.features import group_ids
from mkt.schema import TARGET


def split_indices(frame: pd.DataFrame, test_fraction: float = 0.20, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    groups = group_ids(frame)
    folds = StratifiedGroupKFold(n_splits=int(round(1 / test_fraction)), shuffle=True, random_state=seed)
    candidates = list(folds.split(frame, frame[TARGET], groups))
    target_rate = float(frame[TARGET].mean())
    def distance(pair: tuple[np.ndarray, np.ndarray]) -> tuple[float, float]:
        _, test = pair
        size_error = abs(len(test) / len(frame) - test_fraction)
        rate_error = abs(float(frame.iloc[test][TARGET].mean()) - target_rate)
        return (size_error + rate_error, rate_error)
    train, test = min(candidates, key=distance)
    assert set(groups[train]).isdisjoint(set(groups[test]))
    return np.sort(train), np.sort(test)


def cv_indices(frame: pd.DataFrame, n_splits: int, seed: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    groups = group_ids(frame)
    if len(np.unique(groups)) < n_splits:
        raise ValueError("Too few unique customer groups for requested folds")
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train, val in cv.split(frame, frame[TARGET], groups):
        assert set(groups[train]).isdisjoint(set(groups[val]))
        yield train, val


def describe(frame: pd.DataFrame, train: np.ndarray, test: np.ndarray) -> dict[str, Any]:
    groups = group_ids(frame)
    return {"train_rows": len(train), "test_rows": len(test), "train_positives": int(frame.iloc[train][TARGET].sum()), "test_positives": int(frame.iloc[test][TARGET].sum()), "train_groups": int(len(set(groups[train]))), "test_groups": int(len(set(groups[test]))), "overlap_groups": int(len(set(groups[train]) & set(groups[test])))}
