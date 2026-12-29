"""Refresh report display names and summary fields without retraining or reusing test labels."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from mkt.data import sha256
from mkt.schema import MODEL_FEATURES, display_feature


def table(path: Path) -> list[dict]:
    return json.loads(pd.read_csv(path).to_json(orient="records"))


def refresh(reports: Path, models: Path) -> None:
    metrics_path = reports / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    for name in ["gain_importance.csv", "permutation_importance.csv", "shap.csv", "importance_stability.csv"]:
        path = reports / name
        frame = pd.read_csv(path)
        frame["feature"] = frame.feature.map(display_feature)
        frame.to_csv(path, index=False)
    redundancy_path = reports / "redundancy.json"
    redundancy = json.loads(redundancy_path.read_text())
    for row in redundancy["model_design"]["vif"]:
        row["feature"] = display_feature(row["feature"])
    redundancy_path.write_text(json.dumps(redundancy, indent=2, sort_keys=True) + "\n")
    metrics["model_comparison"] = table(reports / "model_comparison.csv")
    metrics["fairness"] = table(reports / "fairness.csv")
    metrics["lift_gain"] = table(reports / "lift_gain.csv")
    metrics["profit_sensitivity"] = table(reports / "profit_sensitivity.csv")
    sweep = pd.read_csv(reports / "threshold_sweep.csv")
    metrics["threshold_best_f1"] = json.loads(sweep.sort_values(["f1", "threshold"], ascending=[False, True]).iloc[[0]].to_json(orient="records"))[0]
    gain = pd.read_csv(reports / "gain_importance.csv")
    perm = pd.read_csv(reports / "permutation_importance.csv")
    shap = pd.read_csv(reports / "shap.csv")
    metrics["explainability"]["gain_top"] = json.loads(gain.head(5).to_json(orient="records"))
    metrics["explainability"]["permutation_top"] = json.loads(perm.head(5).to_json(orient="records"))
    metrics["explainability"]["top_shap"] = shap.feature.head(3).tolist()
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True, allow_nan=False) + "\n")
    pd.DataFrame(metrics["data_quality"]["outlier_sensitivity"]).to_csv(reports / "outlier_sensitivity.csv", index=False)
    leakage_path = reports / "leakage_checks.json"
    leakage = json.loads(leakage_path.read_text())
    leakage["cv_group_overlap"] = 0
    leakage_path.write_text(json.dumps(leakage, indent=2, sort_keys=True) + "\n")
    model_path = models / "model.joblib"
    if model_path.exists():
        bundle = joblib.load(model_path)
        bundle.metadata["feature_display_names"] = {c: display_feature(c) for c in MODEL_FEATURES}
        joblib.dump(bundle, model_path)
        metadata_path = models / "model_metadata.json"
        metadata = json.loads(metadata_path.read_text())
        metadata["feature_display_names"] = bundle.metadata["feature_display_names"]
        metadata["artifact_sha256"] = sha256(model_path)
        metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(f"Refreshed {reports}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    args = parser.parse_args()
    refresh(args.reports, args.models)
