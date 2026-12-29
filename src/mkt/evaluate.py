"""Repeated grouped evaluation, nested tuning and cluster uncertainty."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from mkt.features import group_ids
from mkt.metrics import ranking_metrics, top_k
from mkt.pipeline import build_pipeline
from mkt.splits import cv_indices

logger = logging.getLogger(__name__)


def model_key(name: str, strategy: str) -> str:
    return f"{name}__{strategy}"


def target_shuffle_auc(frame: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, float]:
    rng = np.random.default_rng(cfg["seed"])
    y = rng.permutation(frame.Response.to_numpy(dtype=int))
    scores = []
    for seed in cfg["split"]["cv_seeds"]:
        for fold_idx, (train_idx, val_idx) in enumerate(cv_indices(frame, cfg["split"]["cv_folds"], seed)):
            model = build_pipeline("logistic", {"C": 1.0, "max_iter": 1000}, "none", seed + fold_idx, n_jobs=1, as_of=cfg["as_of_date"])
            model.fit(frame.iloc[train_idx], y[train_idx])
            prob = model.predict_proba(frame.iloc[val_idx])[:, 1]
            scores.append(float(roc_auc_score(y[val_idx], prob)))
    return {"mean": float(np.mean(scores)), "std": float(np.std(scores)), "folds": len(scores)}


def tune(frame: pd.DataFrame, y: np.ndarray, name: str, strategy: str, trials: list[dict[str, Any]], folds: int, seed: int, cfg: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    splits = list(cv_indices(frame, folds, seed))
    records: list[dict[str, Any]] = []
    for trial_idx, params in enumerate(trials):
        scores = []
        for fold_idx, (train_idx, val_idx) in enumerate(splits):
            model = build_pipeline(name, params, strategy, seed + fold_idx, n_jobs=1, smote_ratio=cfg["imbalance"]["smotenc_ratio"], k_neighbors=cfg["imbalance"]["smotenc_k_neighbors"], as_of=cfg["as_of_date"])
            model.fit(frame.iloc[train_idx], y[train_idx])
            prob = model.predict_proba(frame.iloc[val_idx])[:, 1]
            scores.append(float(average_precision_score(y[val_idx], prob)))
        records.append({"trial": trial_idx, "params": params, "ap_mean": float(np.mean(scores)), "ap_std": float(np.std(scores)), "fold_ap": scores})
    best = max(records, key=lambda r: (r["ap_mean"], -r["trial"]))
    return best["params"], records


def outer_fold(args: tuple[Any, ...]) -> dict[str, Any]:
    frame, y, train_idx, val_idx, seed, fold_idx, name, strategy, cfg = args
    trials = cfg["models"][name]["trials"]
    params, tuning = tune(frame.iloc[train_idx], y[train_idx], name, strategy, trials, cfg["split"]["tuning_folds"], seed + 1000 + fold_idx, cfg)
    model = build_pipeline(name, params, strategy, seed + fold_idx, n_jobs=1, smote_ratio=cfg["imbalance"]["smotenc_ratio"], k_neighbors=cfg["imbalance"]["smotenc_k_neighbors"], as_of=cfg["as_of_date"])
    model.fit(frame.iloc[train_idx], y[train_idx])
    prob = model.predict_proba(frame.iloc[val_idx])[:, 1]
    metrics = ranking_metrics(y[val_idx], prob)
    sampler = model.named_steps["sampler"]
    sampled = {"input": getattr(sampler, "input_sizes_", None), "output": getattr(sampler, "output_sizes_", None)} if strategy == "smotenc" else None
    return {"name": name, "strategy": strategy, "seed": seed, "fold": fold_idx, "val_idx": val_idx, "prob": prob, "metrics": metrics, "params": params, "tuning": tuning, "sampled": sampled}


def repeated_cv(frame: pd.DataFrame, cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    y = frame.Response.to_numpy(dtype=int)
    jobs = []
    for name in cfg["models"]:
        for strategy in cfg["imbalance"]["strategies"]:
            for seed in cfg["split"]["cv_seeds"]:
                for fold_idx, (train_idx, val_idx) in enumerate(cv_indices(frame, cfg["split"]["cv_folds"], seed)):
                    jobs.append((frame, y, train_idx, val_idx, seed, fold_idx, name, strategy, cfg))
    logger.info("Evaluating %d nested outer folds across %d candidates", len(jobs), len(cfg["models"]) * len(cfg["imbalance"]["strategies"]))
    workers = min(int(cfg["training"]["n_jobs"]), len(jobs))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(executor.map(outer_fold, jobs))
    rows = []
    for result in results:
        for idx, prob in zip(result["val_idx"], result["prob"], strict=True):
            rows.append({"row_index": int(idx), "ID": int(frame.iloc[idx].ID), "name": result["name"], "strategy": result["strategy"], "seed": result["seed"], "fold": result["fold"], "y": int(y[idx]), "score": float(prob)})
    return results, pd.DataFrame(rows)


def aggregate_oof(frame: pd.DataFrame, predictions: pd.DataFrame, name: str, strategy: str) -> np.ndarray:
    subset = predictions[(predictions.name == name) & (predictions.strategy == strategy)]
    means = subset.groupby("row_index").score.mean()
    if len(means) != len(frame):
        raise ValueError("OOF predictions do not cover each row exactly once per seed")
    return means.reindex(range(len(frame))).to_numpy()


def cluster_bootstrap(y: np.ndarray, score: np.ndarray, groups: np.ndarray, n: int = 1000, seed: int = 42, comparison: np.ndarray | None = None) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    unique, inverse = np.unique(groups, return_inverse=True)
    group_rows = [np.flatnonzero(inverse == i) for i in range(len(unique))]
    ap = []
    roc = []
    deltas_ap = []
    deltas_roc = []
    for _ in range(n):
        sampled = rng.integers(0, len(unique), len(unique))
        idx = np.concatenate([group_rows[i] for i in sampled])
        yy, ss = y[idx], score[idx]
        if len(np.unique(yy)) < 2:
            continue
        ap.append(float(average_precision_score(yy, ss)))
        roc.append(float(roc_auc_score(yy, ss)))
        if comparison is not None:
            cc = comparison[idx]
            deltas_ap.append(float(average_precision_score(yy, ss) - average_precision_score(yy, cc)))
            deltas_roc.append(float(roc_auc_score(yy, ss) - roc_auc_score(yy, cc)))
    def ci(x: list[float]) -> list[float]:
        return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]
    out: dict[str, Any] = {"ap_ci": ci(ap), "roc_ci": ci(roc)}
    if comparison is not None:
        def paired(x: list[float]) -> dict[str, float]:
            a = np.asarray(x)
            return {"mean": float(a.mean()), "ci_low": float(np.quantile(a, 0.025)), "ci_high": float(np.quantile(a, 0.975)), "p_value": float(min(1, 2 * min((a <= 0).mean(), (a >= 0).mean())))}
        out["paired_ap"] = paired(deltas_ap)
        out["paired_roc"] = paired(deltas_roc)
    return out


def comparison_table(frame: pd.DataFrame, results: list[dict[str, Any]], predictions: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    y = frame.Response.to_numpy(dtype=int)
    groups = group_ids(frame)
    rows = []
    for name in cfg["models"]:
        for strategy in cfg["imbalance"]["strategies"]:
            subset = [r for r in results if r["name"] == name and r["strategy"] == strategy]
            scores = aggregate_oof(frame, predictions, name, strategy)
            ci = cluster_bootstrap(y, scores, groups, n=cfg["training"]["bootstrap_resamples"], seed=cfg["training"]["bootstrap_seed"])
            k = max(1, int(np.floor(len(frame) * cfg["business"]["contact_budget_fraction"])))
            at_budget = top_k(y, scores, k)
            profit = at_budget["responders"] * cfg["business"]["response_margin"] - k * cfg["business"]["contact_cost"]
            rows.append({"model": name, "strategy": strategy, "key": model_key(name, strategy), "ap_mean": float(np.mean([r["metrics"]["average_precision"] for r in subset])), "ap_std": float(np.std([r["metrics"]["average_precision"] for r in subset])), "roc_mean": float(np.mean([r["metrics"]["roc_auc"] for r in subset])), "roc_std": float(np.std([r["metrics"]["roc_auc"] for r in subset])), "oof_ap": float(average_precision_score(y, scores)), "oof_roc": float(roc_auc_score(y, scores)), "ap_ci_low": ci["ap_ci"][0], "ap_ci_high": ci["ap_ci"][1], "roc_ci_low": ci["roc_ci"][0], "roc_ci_high": ci["roc_ci"][1], "brier": float(ranking_metrics(y, scores)["brier"]), "oof_profit_per_1000": float(profit * 1000 / len(frame)), "folds": len(subset)})
    return pd.DataFrame(rows).sort_values(["ap_mean", "model", "strategy"], ascending=[False, True, True]).reset_index(drop=True)


def select_candidate(table: pd.DataFrame, cfg: dict[str, Any]) -> tuple[pd.Series, pd.Series]:
    best_ap = float(table.ap_mean.max())
    candidates = table[table.ap_mean >= best_ap - cfg["selection"]["materiality_band"]].copy()
    simplicity = {"logistic": 0, "gradient_boosting": 1, "random_forest": 2, "xgboost": 3, "lightgbm": 4}
    candidates["simplicity"] = candidates.model.map(simplicity)
    if "oof_profit_per_1000" not in candidates:
        candidates["oof_profit_per_1000"] = 0.0
    candidates = candidates.sort_values(["oof_profit_per_1000", "simplicity", "ap_mean", "model", "strategy"], ascending=[False, True, False, True, True])
    winner = candidates.iloc[0]
    runner = table[table.key != winner.key].iloc[0]
    return winner, runner
