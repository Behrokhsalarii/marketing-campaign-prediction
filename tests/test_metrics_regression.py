import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def test_stored_real_metrics_reproduce_from_predictions():
    metrics_path = Path("reports/metrics.json")
    predictions_path = Path("reports/test_predictions.csv")
    if not metrics_path.exists() or not predictions_path.exists():
        return
    metrics = json.loads(metrics_path.read_text())
    predictions = pd.read_csv(predictions_path)
    assert np.isclose(average_precision_score(predictions.Response, predictions.calibrated_probability), metrics["test"]["average_precision"], atol=1e-12)
    assert np.isclose(roc_auc_score(predictions.Response, predictions.calibrated_probability), metrics["test"]["roc_auc"], atol=1e-12)
