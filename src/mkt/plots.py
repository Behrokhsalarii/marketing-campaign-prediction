"""Deterministic static figures used by reports and notebooks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve


def style() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.18, "figure.facecolor": "white", "axes.facecolor": "white"})


def save(fig: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=145, bbox_inches="tight")
    plt.close(fig)


def roc_pr(y: np.ndarray, score: np.ndarray, folder: Path, prefix: str = "test") -> None:
    style()
    fpr, tpr, _ = roc_curve(y, score)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(fpr, tpr, color="#137C83", linewidth=2, label="model")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#77818A", label="chance")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve (held-out test)")
    ax.legend(frameon=False)
    save(fig, folder / f"{prefix}_roc.png")
    precision, recall, _ = precision_recall_curve(y, score)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(recall, precision, color="#137C83", linewidth=2, label="model")
    ax.axhline(y.mean(), color="#77818A", linestyle="--", label="prior")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision–recall curve (held-out test)")
    ax.legend(frameon=False)
    save(fig, folder / f"{prefix}_pr.png")


def calibration(table: pd.DataFrame, folder: Path) -> None:
    style()
    fig, ax = plt.subplots(figsize=(6, 4))
    for method, rows in table.groupby("method"):
        ax.plot(rows.predicted, rows.observed, marker="o", label=method)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#77818A", label="ideal")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed response rate", title="Reliability (nested OOF)")
    ax.legend(frameon=False)
    save(fig, folder / "calibration.png")


def lift(table: pd.DataFrame, folder: Path) -> None:
    style()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(table.decile, table.lift, color="#137C83")
    ax.axhline(1, linestyle="--", color="#77818A", label="prior")
    ax.set(xlabel="Score decile (1 = highest)", ylabel="Lift vs prior", title="Decile lift (held-out test)")
    ax.legend(frameon=False)
    save(fig, folder / "lift.png")


def profit(table: pd.DataFrame, folder: Path) -> None:
    style()
    fig, ax = plt.subplots(figsize=(6, 4))
    pivot = table.pivot(index="contact_cost", columns="response_margin", values="profit_per_1000")
    im = ax.imshow(pivot.to_numpy(), cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)), labels=pivot.columns)
    ax.set_yticks(range(len(pivot.index)), labels=pivot.index)
    ax.set(xlabel="Response margin (USD, scenario)", ylabel="Contact cost (USD, scenario)", title="Expected profit per 1,000 customers")
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            ax.text(j, i, f"{pivot.iloc[i,j]:.0f}", ha="center", va="center", color="white" if pivot.iloc[i,j] > pivot.to_numpy().max() / 2 else "black")
    fig.colorbar(im, ax=ax, label="USD / 1,000")
    save(fig, folder / "profit_sensitivity.png")
