"""Metrics, uncertainty, business baselines and threshold selection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)


def ranking_metrics(y: np.ndarray, score: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    precision, recall, _ = precision_recall_curve(y, score)
    prevalence = float(y.mean())
    brier = float(brier_score_loss(y, score))
    return {"average_precision": float(average_precision_score(y, score)), "pr_auc_trapezoidal": float(np.trapezoid(precision, recall) * -1), "roc_auc": float(roc_auc_score(y, score)), "brier": brier, "brier_skill_score": float(1 - brier / (prevalence * (1 - prevalence))) if 0 < prevalence < 1 else 0.0, "prevalence": prevalence}


def threshold_metrics(y: np.ndarray, score: np.ndarray, threshold: float, cost: float = 3.0, margin: float = 11.0) -> dict[str, Any]:
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    pred = score >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision = float(tp / (tp + fp)) if tp + fp else 0.0
    recall = float(tp / (tp + fn)) if tp + fn else 0.0
    return {"threshold": float(threshold), "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn), "precision": precision, "recall": recall, "f1": float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0, "accuracy": float((tp + tn) / len(y)), "contact_rate": float(pred.mean()), "contacted": int(pred.sum()), "profit": float(tp * margin - (tp + fp) * cost), "profit_per_1000": float((tp * margin - (tp + fp) * cost) * 1000 / len(y))}


def top_k(y: np.ndarray, score: np.ndarray, k: int) -> dict[str, Any]:
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    k = min(int(k), len(y))
    order = np.argsort(-score, kind="stable")[:k]
    pos = int(y[order].sum())
    return {"k": k, "contacted": k, "responders": pos, "precision": float(pos / k) if k else 0.0, "recall": float(pos / y.sum()) if y.sum() else 0.0, "lift": float(pos / k / y.mean()) if k and y.mean() else 0.0}


def threshold_sweep(y: np.ndarray, score: np.ndarray, cost: float = 3.0, margin: float = 11.0, budget: float = 0.20, precision_floor: float = 0.25) -> tuple[dict[str, Any], pd.DataFrame]:
    thresholds = np.unique(np.r_[np.linspace(0, 1, 101), score, np.nextafter(score, np.inf)])
    rows = [threshold_metrics(y, score, float(t), cost, margin) for t in thresholds]
    table = pd.DataFrame(rows)
    feasible = table[(table.contact_rate <= budget) & (table.precision >= precision_floor) & (table.contacted > 0)]
    if feasible.empty:
        k = max(1, int(np.floor(len(y) * budget)))
        threshold = float(np.sort(score)[-k])
        if np.sum(score >= threshold) > k:
            threshold = float(np.nextafter(threshold, np.inf))
        return threshold_metrics(y, score, threshold, cost, margin), table
    best = feasible.sort_values(["profit", "recall", "threshold"], ascending=[False, False, True]).iloc[0].to_dict()
    return best, table


def bootstrap_ci(y: np.ndarray, score: np.ndarray, n: int = 1000, seed: int = 42, strata: bool = True) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    samples: dict[str, list[float]] = {k: [] for k in ("average_precision", "roc_auc", "brier", "precision", "recall")}
    for _ in range(n):
        idx = np.r_[rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)] if strata else rng.integers(0, len(y), len(y))
        yy, ss = y[idx], score[idx]
        if len(np.unique(yy)) < 2:
            continue
        m = ranking_metrics(yy, ss)
        samples["average_precision"].append(m["average_precision"])
        samples["roc_auc"].append(m["roc_auc"])
        samples["brier"].append(m["brier"])
        samples["precision"].append(float(yy[ss >= 0.5].mean()) if np.any(ss >= 0.5) else 0)
        samples["recall"].append(float(yy[ss >= 0.5].sum() / yy.sum()))
    return {k: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] for k, v in samples.items()}


def paired_ci(deltas: np.ndarray) -> dict[str, float]:
    d = np.asarray(deltas, dtype=float)
    if len(d) < 2:
        return {"mean": float(np.mean(d)), "ci_low": float(np.mean(d)), "ci_high": float(np.mean(d))}
    return {"mean": float(d.mean()), "ci_low": float(np.quantile(d, 0.025)), "ci_high": float(np.quantile(d, 0.975))}


def rule_scores(frame: pd.DataFrame) -> np.ndarray:
    return frame[["AcceptedCmp1", "AcceptedCmp2", "AcceptedCmp3", "AcceptedCmp4", "AcceptedCmp5"]].sum(axis=1).gt(0).astype(float).to_numpy()


def prior_score(frame: pd.DataFrame) -> np.ndarray:
    return frame[["AcceptedCmp1", "AcceptedCmp2", "AcceptedCmp3", "AcceptedCmp4", "AcceptedCmp5"]].sum(axis=1).astype(float).to_numpy()
