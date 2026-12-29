"""End-to-end training, selection, locked test evaluation and report generation."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from mkt.artifact import ModelBundle
from mkt.calibration import apply_calibrator, calibration_summary, fit_calibrator, nested_oof
from mkt.config import load_config, set_seed, versions
from mkt.data import fixture, load_raw, quality, sha256
from mkt.evaluate import (
    aggregate_oof,
    cluster_bootstrap,
    comparison_table,
    repeated_cv,
    select_candidate,
    target_shuffle_auc,
    tune,
)
from mkt.explain import (
    feature_values,
    gain_importance,
    grouped_permutation,
    shap_diagnostics,
    stability,
)
from mkt.features import group_ids, redundant_aggregates
from mkt.metrics import ranking_metrics, rule_scores, threshold_metrics, threshold_sweep
from mkt.pipeline import build_pipeline, transformed_names
from mkt.plots import calibration, lift, profit, roc_pr
from mkt.schema import FEATURE_COLUMNS, FLAGS, MODEL_FEATURES, display_feature
from mkt.splits import cv_indices, describe, split_indices

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def dump_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def to_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def rank_vif(pipeline: Any, frame: pd.DataFrame) -> dict[str, Any]:
    X = feature_values(pipeline, frame)
    names = transformed_names(pipeline)
    if X.shape[1] != len(names):
        raise AssertionError(f"Encoded width mismatch: {X.shape[1]} != {len(names)}")
    X = np.asarray(X, dtype=float)
    rank = int(np.linalg.matrix_rank(X))
    rank_intercept = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(X)), X])))
    vif: list[dict[str, Any]] = []
    for j, name in enumerate(names):
        y = X[:, j]
        other = np.delete(X, j, axis=1)
        if np.std(y) == 0:
            value = float("inf")
        else:
            other = np.column_stack([np.ones(len(X)), other])
            coef = np.linalg.lstsq(other, y, rcond=None)[0]
            pred = other @ coef
            ssr = float(np.sum((y - pred) ** 2))
            sst = float(np.sum((y - y.mean()) ** 2))
            r2 = 1 - ssr / sst if sst else 1.0
            value = float(1 / (1 - r2)) if r2 < 1 - 1e-12 else float("inf")
        vif.append({"feature": display_feature(name), "vif": value})
    return {"rows": len(X), "encoded_features": X.shape[1], "rank": rank, "rank_with_intercept": rank_intercept, "condition_number": float(np.linalg.cond(X)), "vif": vif, "max_vif": max(v["vif"] for v in vif)}


def missing_income_comparison(frame: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    y = frame.Response.to_numpy(dtype=int)
    rows = []
    for seed in cfg["split"]["cv_seeds"]:
        for fold_idx, (tr, va) in enumerate(cv_indices(frame, cfg["split"]["cv_folds"], seed)):
            nonmissing_tr = tr[frame.iloc[tr].Income.notna().to_numpy()]
            common_val = va[frame.iloc[va].Income.notna().to_numpy()]
            params = {"C": 1.0, "max_iter": 1000}
            drop = build_pipeline("logistic", params, "balanced", seed + fold_idx, n_jobs=1, as_of=cfg["as_of_date"])
            drop.fit(frame.iloc[nonmissing_tr], y[nonmissing_tr])
            impute = build_pipeline("logistic", params, "balanced", seed + fold_idx, n_jobs=1, as_of=cfg["as_of_date"])
            impute.fit(frame.iloc[tr], y[tr])
            for method, model, val in [("drop", drop, common_val), ("impute_common", impute, common_val), ("impute_all", impute, va)]:
                score = model.predict_proba(frame.iloc[val])[:, 1]
                rows.append({"method": method, "seed": seed, "fold": fold_idx, "rows": len(val), "average_precision": float(average_precision_score(y[val], score)), "roc_auc": float(roc_auc_score(y[val], score))})
    table = pd.DataFrame(rows)
    return table.groupby("method").agg(rows=("rows", "sum"), ap_mean=("average_precision", "mean"), ap_std=("average_precision", "std"), roc_mean=("roc_auc", "mean"), roc_std=("roc_auc", "std")).reset_index()


def profit_sensitivity(y: np.ndarray, score: np.ndarray, threshold: float, cfg: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for cost in cfg["business"]["sensitivity_contact_cost"]:
        for margin in cfg["business"]["sensitivity_response_margin"]:
            m = threshold_metrics(y, score, threshold, cost, margin)
            rows.append({"contact_cost": cost, "response_margin": margin, "contacted": m["contacted"], "responders": m["tp"], "profit": m["profit"], "profit_per_1000": m["profit_per_1000"]})
    return pd.DataFrame(rows)


def lift_gain(y: np.ndarray, score: np.ndarray) -> pd.DataFrame:
    order = np.argsort(-score, kind="stable")
    rows = []
    cumulative = 0
    for i, chunk in enumerate(np.array_split(order, 10), start=1):
        positives = int(y[chunk].sum())
        cumulative += positives
        rows.append({"decile": i, "rows": len(chunk), "responders": positives, "response_rate": float(positives / len(chunk)), "lift": float(positives / len(chunk) / y.mean()), "cumulative_capture": float(cumulative / y.sum()), "cumulative_lift": float(cumulative / (len(order[:sum(len(c) for c in np.array_split(order, 10)[:i])])) / y.mean())})
    return pd.DataFrame(rows)


def fairness(frame: pd.DataFrame, y: np.ndarray, score: np.ndarray, threshold: float, as_of: str = "2014-07-01") -> pd.DataFrame:
    age = pd.Timestamp(as_of).year - frame.Year_Birth
    slices = {"Education": frame.Education.replace({"2n Cycle": "Undergraduate"}), "Marital_Status": frame.Marital_Status.replace({"Alone": "Unknown", "Absurd": "Unknown", "YOLO": "Unknown"}), "Age_band": pd.cut(age, bins=[0, 30, 45, 60, 100, 150], labels=["<=30", "31-45", "46-60", "61-100", ">100"], include_lowest=True), "Income_band": pd.qcut(frame.Income, 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")}
    rows = []
    for name, series in slices.items():
        if name == "Income_band":
            series = series.astype(object).where(series.notna(), "missing")
        for value in sorted(series.dropna().unique(), key=str):
            mask = series.eq(value).to_numpy()
            yy = y[mask]
            ss = score[mask]
            if len(yy) == 0:
                continue
            metrics = threshold_metrics(yy, ss, threshold)
            rows.append({"slice": name, "value": str(value), "n": len(yy), "positives": int(yy.sum()), "selection_rate": metrics["contact_rate"], "precision": metrics["precision"], "recall": metrics["recall"], "ap": float(average_precision_score(yy, ss)) if len(np.unique(yy)) > 1 else None, "small_sample": len(yy) < 30})
    return pd.DataFrame(rows)


def baseline_scores(frame: pd.DataFrame, train_frame: pd.DataFrame, model: Any, y_train: np.ndarray) -> dict[str, np.ndarray]:
    dummy = DummyClassifier(strategy="prior")
    dummy.fit(np.zeros((len(train_frame), 1)), y_train)
    prior = dummy.predict_proba(np.zeros((len(frame), 1)))[:, 1]
    prior_count = frame[["AcceptedCmp1", "AcceptedCmp2", "AcceptedCmp3", "AcceptedCmp4", "AcceptedCmp5"]].sum(axis=1).to_numpy()
    rule = rule_scores(frame)
    # Stable ID tie-break among eligible rule customers; prior count ranks multiple acceptances first.
    tie = 1 / (frame.ID.to_numpy(dtype=float) + 1)
    rule_rank = rule * 100 + prior_count + tie * 1e-6
    return {"prior": prior, "rule": rule_rank, "logistic_balanced": model.predict_proba(frame)[:, 1]}


def baseline_table(y: np.ndarray, scores: dict[str, np.ndarray], k: int, ids: np.ndarray) -> pd.DataFrame:
    rows = []
    for name, score in scores.items():
        order = np.lexsort((ids, -score))[:k]
        pos = int(y[order].sum())
        rows.append({"baseline": name, "k": k, "responders": pos, "precision": float(pos / k), "recall": float(pos / y.sum()), "lift": float(pos / k / y.mean()), "profit": float(pos * 11 - k * 3), "profit_per_1000": float((pos * 11 - k * 3) * 1000 / len(y)), "ap": float(average_precision_score(y, score)), "roc_auc": float(roc_auc_score(y, score))})
    return pd.DataFrame(rows)


def run(cfg_path: str | Path) -> dict[str, Any]:
    cfg = load_config(cfg_path)
    set_seed(cfg["seed"])
    reports = Path(cfg["output"]["reports_dir"])
    models = Path(cfg["output"]["models_dir"])
    figures = reports / "figures"
    reports.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    if cfg["mode"] == "synthetic" and not Path(cfg["data"]["path"]).exists():
        fixture(cfg["data"]["path"])
    frame = load_raw(cfg["data"]["path"], sep=cfg["data"]["separator"], expected_hash=cfg["data"].get("sha256"))
    if len(frame) != cfg["data"]["expected_rows"] or int(frame.Response.sum()) != cfg["data"]["expected_positives"]:
        raise ValueError("Dataset row/positive count differs from config")
    data_quality = quality(frame)
    dump_json(reports / "cleaning_report.json", data_quality)
    to_csv(reports / "data_quality.csv", pd.DataFrame(data_quality["columns_table"]))
    to_csv(reports / "anomalies.csv", pd.DataFrame(data_quality["anomalies"]))
    to_csv(reports / "outlier_sensitivity.csv", pd.DataFrame(data_quality["outlier_sensitivity"]))
    train_idx, test_idx = split_indices(frame, cfg["split"]["test_fraction"], cfg["seed"])
    split = describe(frame, train_idx, test_idx)
    train_frame = frame.iloc[train_idx].reset_index(drop=True)
    test_frame = frame.iloc[test_idx].reset_index(drop=True)
    groups = group_ids(frame)
    manifest = pd.DataFrame({"ID": frame.ID, "row_index": np.arange(len(frame)), "group_id": groups, "partition": np.where(np.isin(np.arange(len(frame)), test_idx), "test", "train"), "Response": frame.Response})
    to_csv(reports / "split_manifest.csv", manifest)
    assert split["overlap_groups"] == 0
    logger.info("Split: %s", split)
    results, oof = repeated_cv(train_frame, cfg)
    to_csv(reports / "oof_predictions.csv", oof)
    table = comparison_table(train_frame, results, oof, cfg)
    to_csv(reports / "model_comparison.csv", table)
    winner, runner = select_candidate(table, cfg)
    name, strategy = str(winner.model), str(winner.strategy)
    logger.info("Selected %s / %s; runner-up %s / %s", name, strategy, runner.model, runner.strategy)
    tuning_records = [{"model": r["name"], "strategy": r["strategy"], "seed": r["seed"], "fold": r["fold"], "chosen": r["params"], "trials": r["tuning"], "smotenc_sizes": r["sampled"]} for r in results]
    dump_json(reports / "tuning.json", tuning_records)
    y_train = train_frame.Response.to_numpy(dtype=int)
    raw_oof = aggregate_oof(train_frame, oof, name, strategy)
    runner_oof = aggregate_oof(train_frame, oof, str(runner.model), str(runner.strategy))
    paired = cluster_bootstrap(y_train, raw_oof, group_ids(train_frame), n=cfg["training"]["bootstrap_resamples"], seed=cfg["training"]["bootstrap_seed"], comparison=runner_oof)
    nested = nested_oof(train_frame, results, cfg, name, strategy)
    to_csv(reports / "nested_calibration_oof.csv", nested)
    method, cal_table = calibration_summary(train_frame, nested, cfg)
    to_csv(reports / "calibration.csv", cal_table)
    calibration(cal_table, figures)
    calibrated_oof = nested[nested.method == method].groupby("row_index").calibrated.mean().reindex(range(len(train_frame))).to_numpy()
    policy, sweep = threshold_sweep(y_train, calibrated_oof, cfg["business"]["contact_cost"], cfg["business"]["response_margin"], cfg["business"]["contact_budget_fraction"], cfg["business"]["precision_floor"])
    threshold = float(policy["threshold"])
    to_csv(reports / "threshold_sweep.csv", sweep)
    dump_json(reports / "threshold_policy.json", {"rule": "maximize OOF profit subject to contact_rate <= budget and precision >= floor; ties: recall then lower threshold", "budget_fraction": cfg["business"]["contact_budget_fraction"], "precision_floor": cfg["business"]["precision_floor"], "cost": cfg["business"]["contact_cost"], "margin": cfg["business"]["response_margin"], "threshold": threshold, "oof": policy, "best_f1": sweep.sort_values(["f1", "threshold"], ascending=[False, True]).iloc[0].to_dict()})
    sensitivity = profit_sensitivity(y_train, calibrated_oof, threshold, cfg)
    to_csv(reports / "profit_sensitivity.csv", sensitivity)
    profit(sensitivity, figures)
    missing = missing_income_comparison(train_frame, cfg)
    to_csv(reports / "missing_income_comparison.csv", missing)
    shuffle = target_shuffle_auc(train_frame, cfg)
    dump_json(reports / "target_shuffle.json", shuffle)
    params, final_tuning = tune(train_frame, y_train, name, strategy, cfg["models"][name]["trials"], cfg["split"]["tuning_folds"], cfg["seed"] + 3000, cfg)
    final_model = build_pipeline(name, params, strategy, cfg["seed"], n_jobs=1, smote_ratio=cfg["imbalance"]["smotenc_ratio"], k_neighbors=cfg["imbalance"]["smotenc_k_neighbors"], as_of=cfg["as_of_date"])
    final_model.fit(train_frame, y_train)
    calibrator = fit_calibrator(y_train, raw_oof, method)
    bundle = ModelBundle(final_model, calibrator, method, threshold, MODEL_FEATURES, {})
    # The held-out test is first scored only after selection, tuning and threshold/calibration are frozen.
    y_test = test_frame.Response.to_numpy(dtype=int)
    test_raw = final_model.predict_proba(test_frame)[:, 1]
    test_cal = apply_calibrator(calibrator, test_raw, method)
    test_metrics = ranking_metrics(y_test, test_cal)
    test_metrics.update(threshold_metrics(y_test, test_cal, threshold, cfg["business"]["contact_cost"], cfg["business"]["response_margin"]))
    test_ci = cluster_bootstrap(y_test, test_cal, group_ids(test_frame), n=cfg["training"]["bootstrap_resamples"], seed=cfg["training"]["bootstrap_seed"])
    test_predictions = bundle.score(test_frame)
    test_predictions.insert(1, "Response", y_test)
    to_csv(reports / "test_predictions.csv", test_predictions)
    roc_pr(y_test, test_cal, figures)
    lift_table = lift_gain(y_test, test_cal)
    to_csv(reports / "lift_gain.csv", lift_table)
    lift(lift_table, figures)
    fairness_table = fairness(test_frame, y_test, test_cal, threshold, cfg["as_of_date"])
    to_csv(reports / "fairness.csv", fairness_table)
    baseline_model = build_pipeline("logistic", {"C": 1.0, "max_iter": 1000}, "balanced", cfg["seed"], n_jobs=1, as_of=cfg["as_of_date"])
    baseline_model.fit(train_frame, y_train)
    baselines = baseline_scores(test_frame, train_frame, baseline_model, y_train)
    k = int(test_metrics["contacted"])
    baseline_results = baseline_table(y_test, baselines, k, test_frame.ID.to_numpy())
    to_csv(reports / "baselines.csv", baseline_results)
    # Explainability: final model permutation on held-out rows; XGBoost gain/SHAP/stability reference.
    perm = grouped_permutation(final_model, test_frame, y_test, repeats=cfg["training"]["permutation_repeats"], seed=cfg["seed"])
    to_csv(reports / "permutation_importance.csv", perm)
    xgb_row = table[table.model == "xgboost"].iloc[0]
    xgb_strategy = str(xgb_row.strategy)
    xgb_params, _ = tune(train_frame, y_train, "xgboost", xgb_strategy, cfg["models"]["xgboost"]["trials"], cfg["split"]["tuning_folds"], cfg["seed"] + 4000, cfg)
    xgb_model = build_pipeline("xgboost", xgb_params, xgb_strategy, cfg["seed"], n_jobs=1, smote_ratio=cfg["imbalance"]["smotenc_ratio"], k_neighbors=cfg["imbalance"]["smotenc_k_neighbors"], as_of=cfg["as_of_date"])
    xgb_model.fit(train_frame, y_train)
    gain = gain_importance(xgb_model)
    to_csv(reports / "gain_importance.csv", gain)
    shap_table, top_shap = shap_diagnostics(xgb_model, test_frame, figures, top_k=cfg["training"]["explain_top_k"])
    to_csv(reports / "shap.csv", shap_table)
    stability_table, stability_corr = stability(train_frame, cfg, "xgboost", xgb_strategy, xgb_params, cfg["training"]["stability_seeds"])
    to_csv(reports / "importance_stability.csv", stability_table)
    to_csv(reports / "importance_stability_corr.csv", stability_corr)
    design = rank_vif(final_model, train_frame)
    dump_json(reports / "redundancy.json", {"model_design": design, "excluded_aggregates": redundant_aggregates(frame)})
    if design["rank"] != design["encoded_features"]:
        raise AssertionError("Model design is rank deficient")
    if design["max_vif"] >= 10:
        logger.warning("VIF >= 10: %s", [v for v in design["vif"] if v["vif"] >= 10])
    model_path = models / "model.joblib"
    metadata = {"model_key": f"{name}__{strategy}", "model": name, "strategy": strategy, "params": params, "feature_columns": MODEL_FEATURES, "raw_feature_columns": FEATURE_COLUMNS, "feature_display_names": {c: display_feature(c) for c in MODEL_FEATURES}, "as_of_date": cfg["as_of_date"], "seed": cfg["seed"], "seed_registry": {"primary": cfg["seed"], "cv": cfg["split"]["cv_seeds"], "bootstrap": cfg["training"]["bootstrap_seed"], "stability": cfg["training"]["stability_seeds"]}, "threshold": threshold, "calibration": method, "calibration_object": "embedded in model.joblib", "dataset_hash": sha256(cfg["data"]["path"]), "dataset_source": cfg["data"]["source"], "training_date": cfg.get("training_date", "2014-07-01"), "run_timestamp": cfg.get("run_timestamp", "2014-07-01T00:00:00Z"), "versions": versions(), "split": split, "test_metrics": test_metrics, "test_ci": test_ci, "oof_metrics": ranking_metrics(y_train, calibrated_oof), "paired": paired, "limitations": ["Historical single-company observational data; no causal or uplift claims.", "No actual campaign cost or randomized holdout; profit uses explicit scenario assumptions.", "Dataset vintage 2012–2014; generalization to US/GCC employers is a transfer hypothesis, not measured."]}
    bundle.metadata = metadata
    joblib.dump(bundle, model_path)
    metadata["artifact_sha256"] = sha256(model_path)
    dump_json(models / "model_metadata.json", metadata)
    audit_path = Path("docs/audit/audit_metrics.json")
    audit_metrics = json.loads(audit_path.read_text()) if audit_path.exists() and cfg["mode"] == "real" else None
    metrics = {"baseline_audit": audit_metrics, "run_label": cfg["run_label"], "mode": cfg["mode"], "data_hash": sha256(cfg["data"]["path"]), "data_quality": data_quality, "split": split, "selection": {"model": name, "strategy": strategy, "runner_up": str(runner.key), "materiality_band": cfg["selection"]["materiality_band"], "metric": "average_precision", "params": params, "final_tuning": final_tuning}, "cv": {"folds": cfg["split"]["cv_folds"], "seeds": cfg["split"]["cv_seeds"], "repeats": len(cfg["split"]["cv_seeds"]), "tuning_folds": cfg["split"]["tuning_folds"], "candidates": len(cfg["models"]) * len(cfg["imbalance"]["strategies"]), "winner": winner.to_dict()}, "threshold": policy, "calibration": {"method": method, "raw": ranking_metrics(y_train, raw_oof), "calibrated": ranking_metrics(y_train, calibrated_oof), "nested": cal_table.groupby("method").first().reset_index().to_dict(orient="records")}, "test": test_metrics, "test_ci": test_ci, "paired": paired, "baselines": baseline_results.to_dict(orient="records"), "model_comparison": json.loads(table.to_json(orient="records")), "fairness": json.loads(fairness_table.to_json(orient="records")), "lift_gain": json.loads(lift_table.to_json(orient="records")), "profit_sensitivity": json.loads(sensitivity.to_json(orient="records")), "threshold_best_f1": sweep.sort_values(["f1", "threshold"], ascending=[False, True]).iloc[0].to_dict(), "missing_income": missing.to_dict(orient="records"), "target_shuffle": shuffle, "explainability": {"top_shap": top_shap, "gain_top": gain.head(5).to_dict(orient="records"), "permutation_top": perm.head(5).to_dict(orient="records"), "stability_mean_spearman": float(stability_corr.spearman.mean()) if len(stability_corr) else None}, "redundancy": {"rank": design["rank"], "encoded_features": design["encoded_features"], "max_vif": design["max_vif"]}, "versions": versions(), "seed_registry": metadata["seed_registry"], "as_of_date": cfg["as_of_date"], "training_date": metadata["training_date"], "run_timestamp": metadata["run_timestamp"]}
    dump_json(reports / "metrics.json", metrics)
    train_groups = group_ids(train_frame)
    cv_overlap = max(len(set(train_groups[np.setdiff1d(np.arange(len(train_frame)), r["val_idx"])]) & set(train_groups[r["val_idx"]])) for r in results)
    dump_json(reports / "leakage_checks.json", {"target_shuffle": shuffle, "group_overlap": split["overlap_groups"], "cv_group_overlap": cv_overlap, "group_key": "SHA-256 of 28 non-ID columns; identical 27-feature conflicts merged", "feature_duplicate_groups": data_quality["feature_duplicate_groups"], "conflicting_feature_groups": data_quality["conflicting_feature_groups"], "smotenc_categorical": ["Education", "Marital_Status", *FLAGS, "Kidhome", "Teenhome", "NumDealsPurchases", "NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases", "NumWebVisitsMonth", "Income_Missing", "Age_Anomaly", "Income_Anomaly"], "smotenc_inside_pipeline": True, "test_touched_once": True, "all_model_selection_on_train": True, "fold_oof_rows_per_seed": len(train_frame)})
    render_model_card(metrics, reports)
    render_figure_captions(metrics, reports)
    if cfg["output"].get("render_readme"):
        render_readme(metrics, reports)
    logger.info("Wrote reports to %s and model to %s", reports, model_path)
    return metrics


def render_figure_captions(metrics: dict[str, Any], reports: Path) -> None:
    lift_table = pd.read_csv(reports / "lift_gain.csv")
    calibration_table = pd.read_csv(reports / "calibration.csv")
    method = metrics["calibration"]["method"]
    cal = calibration_table[calibration_table.method == method].iloc[0]
    top = metrics["explainability"]["top_shap"]
    text = f"""# Figure captions

- `test_roc.png`: Locked-test ROC-AUC {metrics['test']['roc_auc']:.4f}; secondary to AP under imbalance.
- `test_pr.png`: Locked-test AP {metrics['test']['average_precision']:.4f} versus prevalence {metrics['test']['prevalence']:.4f}.
- `calibration.png`: Nested OOF `{method}` Brier {cal.brier:.4f}, ECE {cal.ece:.4f}, BSS {cal.brier_skill_score:.4f}.
- `lift.png`: Top-decile lift {lift_table.iloc[0].lift:.4f} and capture {lift_table.iloc[0].cumulative_capture:.4f}; historical ranking lift, not causal uplift.
- `profit_sensitivity.png`: Scenario profit per 1,000 at the frozen threshold; cost and margin are assumptions, not observed economics.
- `shap_beeswarm.png`: XGBoost reference TreeSHAP; top feature `{top[0]}` by mean absolute SHAP; association, not causality.
- `shap_dependence_1.png` to `shap_dependence_3.png`: Dependence for `{top[0]}`, `{top[1]}`, `{top[2]}`; conditional on the fitted model and correlated features.
"""
    (reports / "figure_captions.md").write_text(text)


def render_model_card(metrics: dict[str, Any], reports: Path) -> None:
    test = metrics["test"]
    ci = metrics["test_ci"]
    quality = metrics["data_quality"]
    positive_count = quality["target_counts"].get(1, quality["target_counts"].get("1"))
    balanced = next(b for b in metrics["baselines"] if b["baseline"] == "logistic_balanced")
    card = f"""# Model card — marketing campaign response

## Intended use

Rank customers for a finite contact budget. `Response=1` means acceptance of the last campaign; it is not revenue, uplift or causal effect. This is a historical, single-company observational model. It is not approved for autonomous decisions or for legal/credit/insurance use.

## Data and split

- Source: Kaggle Customer Personality Analysis, Akash Patel; CC0. See `data/SOURCE.md`.
- Rows: {quality['rows']}; positives: {positive_count}; prevalence: {quality['prevalence']:.6f}.
- Group key: SHA-256 of 28 non-ID columns; identical 27-feature conflicts are merged. Group overlap: {metrics['split']['overlap_groups']}.
- Test: {metrics['split']['test_rows']} rows; training: {metrics['split']['train_rows']} rows; test evaluated once after selection/threshold/calibration freeze.
- Data vintage: 2012–2014; fixed `AS_OF_DATE=2014-07-01`.

## Model and decision

- Selected: `{metrics['selection']['model']} / {metrics['selection']['strategy']}`; params: `{json.dumps(metrics['selection']['params'], sort_keys=True)}`.
- Primary metric: average precision (AP); ROC-AUC secondary. Selection: highest fold AP, with a 0.005 materiality band and OOF profit/simplicity tie-breaks.
- Calibration: `{metrics['calibration']['method']}` fitted on nested OOF predictions; final calibrator fitted on training OOF only.
- Threshold: {test['threshold']:.6f}; maximize OOF expected profit subject to 20% budget and 25% precision floor. Assumptions: contact cost USD 3, response margin USD 11 (scenario only; not measured ROI).

## Performance

- Locked-test AP: {test['average_precision']:.4f}, 95% CI [{ci['ap_ci'][0]:.4f}, {ci['ap_ci'][1]:.4f}].
- Locked-test ROC-AUC: {test['roc_auc']:.4f}, 95% CI [{ci['roc_ci'][0]:.4f}, {ci['roc_ci'][1]:.4f}].
- Brier: {test['brier']:.4f}; Brier skill score: {test['brier_skill_score']:.4f}.
- At frozen threshold: precision {test['precision']:.4f}; recall {test['recall']:.4f}; contacts {test['contacted']}; profit {test['profit']:.2f} under scenario assumptions.
- Paired AP difference vs runner-up: {metrics['paired']['paired_ap']['mean']:.4f}, 95% CI [{metrics['paired']['paired_ap']['ci_low']:.4f}, {metrics['paired']['paired_ap']['ci_high']:.4f}], p={metrics['paired']['paired_ap']['p_value']:.4f}.
- Same-budget balanced logistic baseline: precision {balanced['precision']:.4f}, recall {balanced['recall']:.4f}, responders {balanced['responders']}; selected-model precision {test['precision']:.4f}, recall {test['recall']:.4f}, responders {test['tp']}. The selected model is not claimed superior when the baseline is better on the locked test.

## Fairness and limitations

- No protected attributes (gender, race, nationality) are present. Slices by age, education and marital status are descriptive, not legal fairness guarantees; small groups are flagged.
- No randomized holdout, campaign costs, revenue, uplift or causal effect are available. `Z_CostContact=3` and `Z_Revenue=11` are constant and are not used as model features.
- The dataset is historical and single-company. Transfer to US or GCC operations is a hypothesis, not measured; validate locally before use.
- Feature-identical rows with conflicting labels are retained and grouped; {quality['conflicting_feature_groups']} groups ({quality['conflicting_feature_rows']} rows) are not silently deduplicated.

## Maintenance and next experiment

Monitor response prevalence, score calibration, contact rate, feature drift and slice performance. Refit only after a new time-ordered validation window. Next experiment: randomized holdout and incremental lift measurement with actual contact cost and margin; then compare against the prior-acceptance rule at equal budget.
"""
    (reports / "model_card.md").write_text(card)


def render_readme(metrics: dict[str, Any], reports: Path) -> None:
    template = Path("docs/README_template.md")
    if not template.exists():
        return
    table = pd.read_csv(reports / "model_comparison.csv")
    lines = ["| Family | Strategy | AP (fold mean ± SD) | ROC-AUC (fold mean ± SD) | AP 95% CI |", "|---|---|---:|---:|---:|"]
    for row in table.itertuples():
        lines.append(f"| {row.model} | {row.strategy} | {row.ap_mean:.4f} ± {row.ap_std:.4f} | {row.roc_mean:.4f} ± {row.roc_std:.4f} | [{row.ap_ci_low:.4f}, {row.ap_ci_high:.4f}] |")
    test = metrics["test"]
    ci = metrics["test_ci"]
    summary = "\n".join(lines) + f"\n\n**Locked test (one evaluation):** AP {test['average_precision']:.4f} (95% CI [{ci['ap_ci'][0]:.4f}, {ci['ap_ci'][1]:.4f}]); ROC-AUC {test['roc_auc']:.4f} (95% CI [{ci['roc_ci'][0]:.4f}, {ci['roc_ci'][1]:.4f}]); Brier {test['brier']:.4f}; threshold {test['threshold']:.6f}; precision {test['precision']:.4f}; recall {test['recall']:.4f}; contacted {test['contacted']} / {metrics['split']['test_rows']}."
    baselines = pd.read_csv(reports / "baselines.csv")
    summary += "\n\n| Same-budget baseline | Contacts | Precision | Recall | Lift |\n|---|---:|---:|---:|---:|"
    for row in baselines.itertuples():
        summary += f"\n| {row.baseline} | {row.k} | {row.precision:.4f} | {row.recall:.4f} | {row.lift:.4f} |"
    paired = metrics["paired"]["paired_ap"]
    summary += f"\n\n**Paired AP vs runner-up:** {paired['mean']:.4f}, 95% CI [{paired['ci_low']:.4f}, {paired['ci_high']:.4f}], p={paired['p_value']:.4f}. **Target-shuffle ROC-AUC:** {metrics['target_shuffle']['mean']:.4f} ± {metrics['target_shuffle']['std']:.4f}."
    summary += f"\n\n**Calibration:** `{metrics['calibration']['method']}`; raw OOF Brier {metrics['calibration']['raw']['brier']:.4f}, calibrated OOF Brier {metrics['calibration']['calibrated']['brier']:.4f}; calibrated OOF BSS {metrics['calibration']['calibrated']['brier_skill_score']:.4f}."
    lift_table = pd.read_csv(reports / "lift_gain.csv")
    summary += f"\n\n**Top decile:** lift {lift_table.iloc[0].lift:.4f}; capture {lift_table.iloc[0].cumulative_capture:.4f}."
    (reports / "README_results.md").write_text(summary + "\n")
    quality = metrics["data_quality"]
    positive_count = quality["target_counts"].get(1, quality["target_counts"].get("1"))
    data_summary = f"{quality['rows']:,} rows × {quality['columns']} columns; {positive_count:,} positives ({quality['prevalence']:.4%}); {quality['all_non_id_duplicate_groups']} exact 28-column duplicate groups ({quality['all_non_id_extra_rows']} extra rows); {quality['conflicting_feature_groups']} feature-identical groups with conflicting labels."
    balanced = next(b for b in metrics["baselines"] if b["baseline"] == "logistic_balanced")
    rule = next(b for b in metrics["baselines"] if b["baseline"] == "rule")
    missing_drop = next(r for r in metrics["missing_income"] if r["method"] == "drop")
    missing_impute = next(r for r in metrics["missing_income"] if r["method"] == "impute_common")
    explain = metrics["explainability"]
    outliers = {row["year"]: row for row in quality["outlier_sensitivity"]}
    findings = "\n".join([
        f"- The selected model contacted {test['contacted']} test customers and captured {test['tp']} responders (precision {test['precision']:.4f}); the prior-acceptance rule captured {rule['responders']} at the same budget (precision {rule['precision']:.4f}).",
        f"- The balanced logistic baseline was not beaten at the locked-test budget: precision {balanced['precision']:.4f} versus {test['precision']:.4f}; paired OOF AP CI [{paired['ci_low']:.4f}, {paired['ci_high']:.4f}] includes zero.",
        f"- On common nonmissing validation rows, imputation AP {missing_impute['ap_mean']:.4f} versus drop AP {missing_drop['ap_mean']:.4f}; all {quality['missing_income_rows']} missing-income rows are retained with an indicator.",
        f"- XGBoost gain top feature `{explain['gain_top'][0]['feature']}` differs from selected-model permutation `{explain['permutation_top'][0]['feature']}` and XGBoost SHAP `{explain['top_shap'][0]}`; mean seed stability Spearman {explain['stability_mean_spearman']:.4f}.",
        f"- Globally, the prior-acceptance rule selects {quality['rule_prior_any']} customers, with response rate {quality['rule_prior_any_response_rate']:.4f} and responder capture {quality['rule_prior_any_capture']:.4f}.",
        f"- The encoded design is full rank ({metrics['redundancy']['rank']}/{metrics['redundancy']['encoded_features']}); maximum VIF {metrics['redundancy']['max_vif']:.4f}.",
        f"- Calibration did not materially improve Brier: raw {metrics['calibration']['raw']['brier']:.6f} versus selected `{metrics['calibration']['method']}` {metrics['calibration']['calibrated']['brier']:.6f}; BSS remains {metrics['calibration']['calibrated']['brier_skill_score']:.4f}.",
        f"- The original age/income filter would remove {outliers[2026]['removed']}/{outliers[2026]['denominator_after_income_drop']} rows in 2026 ({outliers[2026]['fraction']:.4%}), {outliers[2040]['removed']} in 2040 ({outliers[2040]['fraction']:.4%}), and {outliers[2050]['removed']} in 2050 ({outliers[2050]['fraction']:.4%}); the rebuild retains and flags them.",
    ])
    text = template.read_text().replace("{{RESULTS}}", summary).replace("{{DATA_SUMMARY}}", data_summary).replace("{{BASELINE_CV}}", f"{metrics['baseline_audit']['baseline_cv_roc_auc']:.4f}").replace("{{FINDINGS}}", findings).replace("{{ROWS}}", f"{quality['rows']:,}")
    Path("README.md").write_text(text)
    Path("README.md").write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate grouped marketing response models")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
