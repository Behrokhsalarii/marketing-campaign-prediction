import json
from pathlib import Path

import numpy as np
import pandas as pd

from mkt.metrics import threshold_metrics, threshold_sweep


def test_threshold_reproduces_from_oof():
    y = np.array([0, 0, 0, 1, 1, 0, 1, 0, 1, 0])
    score = np.array([0.1, 0.2, 0.3, 0.8, 0.7, 0.4, 0.9, 0.2, 0.6, 0.1])
    policy, sweep = threshold_sweep(y, score, cost=3, margin=11, budget=0.5, precision_floor=0.25)
    assert policy["contact_rate"] <= 0.5
    assert policy["precision"] >= 0.25
    assert policy == threshold_metrics(y, score, policy["threshold"], 3, 11)
    assert len(sweep) > 100


def test_stored_threshold_policy_if_present():
    policy_path = Path("reports/threshold_policy.json")
    sweep_path = Path("reports/threshold_sweep.csv")
    if not policy_path.exists() or not sweep_path.exists():
        return
    policy = json.loads(policy_path.read_text())
    sweep = pd.read_csv(sweep_path)
    row = sweep.iloc[(sweep.threshold - policy["threshold"]).abs().argsort()[:1]].iloc[0]
    assert np.isclose(row.profit, policy["oof"]["profit"])
