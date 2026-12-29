"""Gain, grouped permutation, SHAP and seed stability diagnostics."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from mkt.features import group_ids
from mkt.pipeline import build_pipeline, transformed_names
from mkt.plots import save, style
from mkt.schema import display_feature

logger = logging.getLogger(__name__)


def feature_values(pipeline: Any, frame: pd.DataFrame) -> np.ndarray:
    frame = pipeline.named_steps["features"].transform(frame)
    frame = pipeline.named_steps["preprocess"].transform(frame)
    return pipeline.named_steps["names"].transform(pipeline.named_steps["encode"].transform(frame))


def grouped_permutation(pipeline: Any, frame: pd.DataFrame, y: np.ndarray, repeats: int = 3, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    groups = group_ids(frame)
    unique = np.unique(groups)
    base = average_precision_score(y, pipeline.predict_proba(frame)[:, 1])
    rows = []
    for col in frame.columns:
        if col in ("ID", "Response"):
            continue
        deltas = []
        for _ in range(repeats):
            permuted = frame.copy()
            group_values = {g: frame.loc[groups == g, col].iloc[0] for g in unique}
            shuffled = rng.permutation(unique)
            for g, source in zip(unique, shuffled, strict=True):
                permuted.loc[groups == g, col] = group_values[source]
            score = pipeline.predict_proba(permuted)[:, 1]
            deltas.append(base - average_precision_score(y, score))
        rows.append({"feature": display_feature(col), "importance": float(np.mean(deltas)), "std": float(np.std(deltas))})
    return pd.DataFrame(rows).sort_values("importance", ascending=False).reset_index(drop=True)


def gain_importance(pipeline: Any) -> pd.DataFrame:
    model = pipeline.named_steps["model"]
    names = transformed_names(pipeline)
    values = None
    if hasattr(model, "booster"):
        booster = model.get_booster()
        scores = booster.get_score(importance_type="gain")
        values = np.array([scores.get(name, scores.get(f"f{i}", 0.0)) for i, name in enumerate(names)])
    elif hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    elif hasattr(model, "coef_"):
        values = np.abs(model.coef_[0])
    if values is None:
        values = np.zeros(len(names))
    return pd.DataFrame({"feature": [display_feature(n) for n in names], "importance": values}).sort_values("importance", ascending=False).reset_index(drop=True)


def shap_diagnostics(pipeline: Any, frame: pd.DataFrame, folder: Path, top_k: int = 100) -> tuple[pd.DataFrame, list[str]]:
    model = pipeline.named_steps["model"]
    X = feature_values(pipeline, frame)
    names = transformed_names(pipeline)
    display_names = [display_feature(n) for n in names]
    Xdf = pd.DataFrame(np.asarray(X), columns=display_names)
    if hasattr(model, "get_booster") or hasattr(model, "booster_") or hasattr(model, "estimators_"):
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(Xdf)
    else:
        explainer = shap.LinearExplainer(model, Xdf)
        values = explainer.shap_values(Xdf)
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[:, :, -1]
    if values.ndim != 2:
        raise ValueError(f"Unexpected SHAP shape: {values.shape}")
    abs_mean = np.abs(values).mean(axis=0)
    table = pd.DataFrame({"feature": display_names, "mean_abs_shap": abs_mean}).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    style()
    fig, _ = plt.subplots(figsize=(7, 5))
    shap.plots.beeswarm(shap.Explanation(values=values, data=Xdf.to_numpy(), feature_names=display_names), show=False, max_display=min(top_k, 15))
    save(fig, folder / "shap_beeswarm.png")
    top = table.feature.head(3).tolist()
    for i, feature in enumerate(top):
        idx = display_names.index(feature)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(Xdf[feature], values[:, idx], s=14, alpha=0.6, color="#137C83")
        ax.axhline(0, color="#77818A", linestyle="--")
        ax.set(xlabel=feature, ylabel="SHAP value", title=f"SHAP dependence: {feature}")
        save(fig, folder / f"shap_dependence_{i+1}.png")
    return table, top


def stability(frame: pd.DataFrame, cfg: dict[str, Any], name: str, strategy: str, params: dict[str, Any], seeds: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = frame.Response.to_numpy(dtype=int)
    rankings = []
    for seed in seeds:
        model = build_pipeline(name, params, strategy, seed, n_jobs=1, smote_ratio=cfg["imbalance"]["smotenc_ratio"], k_neighbors=cfg["imbalance"]["smotenc_k_neighbors"], as_of=cfg["as_of_date"])
        model.fit(frame, y)
        gain = gain_importance(model)
        gain["rank"] = np.arange(1, len(gain) + 1)
        rankings.append(gain.set_index("feature")["rank"].rename(str(seed)))
    table = pd.concat(rankings, axis=1).reset_index()
    correlations = []
    for i, seed_a in enumerate(seeds):
        for seed_b in seeds[i + 1:]:
            rho = spearmanr(table[str(seed_a)], table[str(seed_b)]).statistic
            correlations.append({"seed_a": seed_a, "seed_b": seed_b, "spearman": float(rho)})
    return table, pd.DataFrame(correlations)
