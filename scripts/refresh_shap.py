"""Regenerate XGBoost reference SHAP figures with snake_case display labels."""

from pathlib import Path

import pandas as pd

from mkt.config import load_config, set_seed
from mkt.data import load_raw
from mkt.evaluate import tune
from mkt.explain import shap_diagnostics
from mkt.pipeline import build_pipeline
from mkt.splits import split_indices

cfg = load_config("config/config.yaml")
set_seed(cfg["seed"])
frame = load_raw(cfg["data"]["path"], expected_hash=cfg["data"]["sha256"])
train_idx, test_idx = split_indices(frame, cfg["split"]["test_fraction"], cfg["seed"])
train = frame.iloc[train_idx].reset_index(drop=True)
test = frame.iloc[test_idx].reset_index(drop=True).drop(columns=["Response"])
comparison = pd.read_csv("reports/model_comparison.csv")
strategy = str(comparison[comparison.model == "xgboost"].iloc[0].strategy)
params, _ = tune(train, train.Response.to_numpy(), "xgboost", strategy, cfg["models"]["xgboost"]["trials"], cfg["split"]["tuning_folds"], cfg["seed"] + 4000, cfg)
model = build_pipeline("xgboost", params, strategy, cfg["seed"], n_jobs=1, smote_ratio=cfg["imbalance"]["smotenc_ratio"], k_neighbors=cfg["imbalance"]["smotenc_k_neighbors"], as_of=cfg["as_of_date"])
model.fit(train, train.Response.to_numpy())
folder = Path("reports/figures")
shap_table, _ = shap_diagnostics(model, test, folder, top_k=cfg["training"]["explain_top_k"])
shap_table.to_csv("reports/shap.csv", index=False)
print("Regenerated SHAP figures with snake_case labels")
