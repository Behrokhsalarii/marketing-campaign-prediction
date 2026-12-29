"""Nested, out-of-fold calibration without validation leakage."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from mkt.metrics import ranking_metrics
from mkt.pipeline import build_pipeline
from mkt.splits import cv_indices


def fit_calibrator(y: np.ndarray, score: np.ndarray, method: str) -> Any:
    if method == "sigmoid":
        p = np.clip(score, 1e-6, 1 - 1e-6)
        model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        model.fit(np.log(p / (1 - p)).reshape(-1, 1), y)
        return model
    if method == "isotonic":
        model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        model.fit(score, y)
        return model
    raise ValueError(f"Unknown calibration method: {method}")


def apply_calibrator(model: Any, score: np.ndarray, method: str) -> np.ndarray:
    if method == "sigmoid":
        p = np.clip(score, 1e-6, 1 - 1e-6)
        return model.predict_proba(np.log(p / (1 - p)).reshape(-1, 1))[:, 1]
    return model.predict(score)


def nested_oof(frame: pd.DataFrame, outer_results: list[dict[str, Any]], cfg: dict[str, Any], name: str, strategy: str) -> pd.DataFrame:
    y = frame.Response.to_numpy(dtype=int)
    outputs = []
    for result in outer_results:
        if result["name"] != name or result["strategy"] != strategy:
            continue
        val_idx = result["val_idx"]
        train_idx = np.setdiff1d(np.arange(len(frame)), val_idx)
        train_frame = frame.iloc[train_idx]
        train_y = y[train_idx]
        inner_scores = np.zeros(len(train_idx))
        for fold_idx, (tr, va) in enumerate(cv_indices(train_frame, cfg["split"]["tuning_folds"], result["seed"] + 2000 + result["fold"])):
            model = build_pipeline(name, result["params"], strategy, result["seed"] + 2000 + result["fold"] + fold_idx, n_jobs=1, smote_ratio=cfg["imbalance"]["smotenc_ratio"], k_neighbors=cfg["imbalance"]["smotenc_k_neighbors"], as_of=cfg["as_of_date"])
            model.fit(train_frame.iloc[tr], train_y[tr])
            inner_scores[va] = model.predict_proba(train_frame.iloc[va])[:, 1]
        outer_scores = result["prob"]
        for method in cfg["training"]["calibration_methods"]:
            calibrator = fit_calibrator(train_y, inner_scores, method)
            calibrated = apply_calibrator(calibrator, outer_scores, method)
            for idx, raw, cal in zip(val_idx, outer_scores, calibrated, strict=True):
                outputs.append({"row_index": int(idx), "ID": int(frame.iloc[idx].ID), "seed": result["seed"], "fold": result["fold"], "y": int(y[idx]), "raw": float(raw), "method": method, "calibrated": float(cal)})
    return pd.DataFrame(outputs)


def calibration_summary(frame: pd.DataFrame, nested: pd.DataFrame, cfg: dict[str, Any]) -> tuple[str, pd.DataFrame]:
    y = frame.Response.to_numpy(dtype=int)
    raw = nested[nested.method == cfg["training"]["calibration_methods"][0]].groupby("row_index").raw.mean().reindex(range(len(frame))).to_numpy()
    rows = []
    for method in ["raw", *cfg["training"]["calibration_methods"]]:
        scores = raw if method == "raw" else nested[nested.method == method].groupby("row_index").calibrated.mean().reindex(range(len(frame))).to_numpy()
        metrics = ranking_metrics(y, scores)
        bins = np.linspace(0, 1, 11)
        index = np.digitize(scores, bins[1:-1], right=True)
        ece = 0.0
        for b in range(10):
            mask = index == b
            if mask.any():
                obs = float(y[mask].mean())
                pred = float(scores[mask].mean())
                ece += float(mask.mean() * abs(obs - pred))
                rows.append({"method": method, "bin": b, "bin_low": float(bins[b]), "bin_high": float(bins[b + 1]), "count": int(mask.sum()), "observed": obs, "predicted": pred, "brier": metrics["brier"], "brier_skill_score": metrics["brier_skill_score"], "calibration_in_large": float(scores.mean() - y.mean()), "ece": 0.0})
        for row in rows:
            if row["method"] == method:
                row["ece"] = ece
    table = pd.DataFrame(rows)
    summary = table.groupby("method").agg({"brier": "first", "brier_skill_score": "first", "ece": "first", "calibration_in_large": "first"}).reset_index()
    chosen = summary[summary.method != "raw"].sort_values(["brier", "method"], ascending=[True, True]).iloc[0].method
    return str(chosen), table
