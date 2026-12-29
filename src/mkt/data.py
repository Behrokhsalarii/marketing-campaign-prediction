"""Real data loading, quality audit and deterministic fixture generation."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mkt.schema import EDUCATION, FEATURE_COLUMNS, MARITAL, RAW_COLUMNS, TARGET

logger = logging.getLogger(__name__)


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_raw(path: str | Path, sep: str = "\t", expected_hash: str | None = None) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset missing: {path}. Run python -m mkt.data --download.")
    if expected_hash and sha256(path) != expected_hash:
        raise ValueError(f"SHA-256 mismatch for {path}")
    frame = pd.read_csv(path, sep=sep)
    if list(frame.columns) != RAW_COLUMNS:
        raise ValueError(f"Schema mismatch: {frame.columns.tolist()}")
    if frame["ID"].isna().any() or frame["ID"].duplicated().any():
        raise ValueError("ID must exist and be unique; non-ID duplicates are handled separately")
    if frame[TARGET].isna().any() or not set(frame[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Response must contain 0 or 1 without nulls")
    return frame


def quality(frame: pd.DataFrame) -> dict[str, Any]:
    cols = [c for c in frame if c != "ID"]
    feature_dups = frame.duplicated(subset=FEATURE_COLUMNS, keep=False)
    feature_groups = frame.loc[feature_dups].groupby(FEATURE_COLUMNS, dropna=False).size()
    target_groups = frame.loc[frame.duplicated(subset=cols, keep=False)].groupby(cols, dropna=False).size()
    conflicting = frame.groupby(FEATURE_COLUMNS, dropna=False)[TARGET].nunique()
    conflicts = conflicting[conflicting > 1]
    conflict_sizes = feature_groups.reindex(conflicts.index).dropna()
    label_counts = frame[TARGET].value_counts().sort_index().to_dict()
    dates = pd.to_datetime(frame.Dt_Customer, format="%d-%m-%Y", errors="coerce")
    complete_income = frame[frame.Income.notna()]
    outlier_sensitivity = []
    for year in [2014, 2026, 2040, 2050]:
        age = year - complete_income.Year_Birth
        mask = (age > 90) | (complete_income.Income > 200000)
        outlier_sensitivity.append({"year": year, "denominator_after_income_drop": len(complete_income), "removed": int(mask.sum()), "fraction": float(mask.mean()), "age_over_90": int((age > 90).sum()), "income_over_200000": int((complete_income.Income > 200000).sum())})
    prior_any = frame[["AcceptedCmp1", "AcceptedCmp2", "AcceptedCmp3", "AcceptedCmp4", "AcceptedCmp5"]].sum(axis=1).gt(0)
    anomalies = [
        {"issue": "Missing Income", "count": int(frame.Income.isna().sum()), "action": "Retain; fold-local median imputation plus missing indicator; compare drop vs impute."},
        {"issue": "Junk Marital_Status", "count": int(frame.Marital_Status.isin(["Alone", "Absurd", "YOLO"]).sum()), "action": "Map to Unknown; do not silently call them Single."},
        {"issue": "Impossible birth years", "count": int((frame.Year_Birth < 1914).sum()), "action": "Retain and flag Age_Anomaly; fixed AS_OF_DATE=2014-07-01."},
        {"issue": "Income > 200000", "count": int((frame.Income > 200000).sum()), "action": "Retain, flag Income_Anomaly, log-transform and robust-scale."},
        {"issue": "Education typo 2n Cycle", "count": int((frame.Education == "2n Cycle").sum()), "action": "Map to Undergraduate; preserve other levels."},
        {"issue": "Constant Z_CostContact/Z_Revenue", "count": 2, "action": "Exclude from features; use only as explicit scenario assumptions."},
        {"issue": "Exact 28 non-ID duplicates", "count": int(frame.duplicated(subset=cols).sum()), "action": "Retain rows; group by hash to prevent split leakage."},
        {"issue": "Feature-identical conflicting labels", "count": int(conflict_sizes.sum()), "action": "Merge 27-feature groups across labels; retain conflicting rows."},
    ]
    table = []
    for col in frame:
        series = frame[col]
        dtype = str(series.dtype)
        distinct = int(series.nunique(dropna=True))
        missing = int(series.isna().sum())
        negative = int((pd.to_numeric(series, errors="coerce") < 0).sum()) if col not in ("Education", "Marital_Status", "Dt_Customer") else 0
        table.append({"column": col, "dtype": dtype, "missing": missing, "distinct": distinct, "negative": negative, "constant": distinct <= 1})
    return {
        "rows": len(frame), "columns": len(frame.columns), "target_counts": label_counts,
        "prevalence": float(frame[TARGET].mean()), "duplicate_ids": int(frame.ID.duplicated().sum()),
        "all_non_id_duplicate_rows": int(frame.duplicated(subset=cols, keep=False).sum()),
        "all_non_id_duplicate_groups": len(target_groups),
        "all_non_id_extra_rows": int(frame.duplicated(subset=cols).sum()),
        "feature_duplicate_rows": int(feature_dups.sum()), "feature_duplicate_groups": len(feature_groups),
        "feature_duplicate_extra_rows": int(frame.duplicated(subset=FEATURE_COLUMNS).sum()),
        "conflicting_feature_groups": len(conflicts), "conflicting_feature_rows": int(conflict_sizes.sum()),
        "missing_income_responders": int(frame.loc[frame.Income.isna(), TARGET].sum()),
        "missing_income_rows": int(frame.Income.isna().sum()),
        "education_counts": frame.Education.value_counts().to_dict(),
        "marital_counts": frame.Marital_Status.value_counts().to_dict(),
        "income_min": float(frame.Income.min()), "income_median": float(frame.Income.median()),
        "income_max": float(frame.Income.max()), "birth_min": int(frame.Year_Birth.min()),
        "birth_max": int(frame.Year_Birth.max()), "dt_min": str(dates.min().date()),
        "dt_max": str(dates.max().date()), "outlier_sensitivity": outlier_sensitivity, "rule_prior_any": int(prior_any.sum()), "rule_prior_any_responders": int(frame.loc[prior_any, TARGET].sum()), "rule_prior_any_response_rate": float(frame.loc[prior_any, TARGET].mean()), "rule_prior_any_capture": float(frame.loc[prior_any, TARGET].sum() / frame[TARGET].sum()), "anomalies": anomalies, "columns_table": table,
    }


def download(destination: str | Path = "data/raw/marketing_campaign.csv") -> Path:
    import io
    import zipfile

    import requests

    url = "https://www.kaggle.com/api/v1/datasets/download/imakash3011/customer-personality-analysis"
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        names = [n for n in archive.namelist() if n.endswith("marketing_campaign.csv")]
        if len(names) != 1:
            raise ValueError(f"Unexpected Kaggle archive: {archive.namelist()}")
        destination.write_bytes(archive.read(names[0]))
    return destination


def fixture(path: str | Path = "data/fixture/marketing_campaign.csv", n: int = 600, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    x = pd.DataFrame(index=idx)
    x["ID"] = idx + 10000
    x["Year_Birth"] = rng.integers(1945, 1997, n)
    x["Education"] = rng.choice(EDUCATION, n, p=[0.50, 0.22, 0.17, 0.09, 0.02])
    x["Marital_Status"] = rng.choice(MARITAL, n, p=[0.38, 0.26, 0.21, 0.10, 0.035, 0.006, 0.005, 0.004])
    x["Income"] = rng.lognormal(mean=10.75, sigma=0.45, size=n).round(0)
    x.loc[rng.choice(idx, max(1, int(n * 0.01)), replace=False), "Income"] = np.nan
    x["Kidhome"] = rng.choice([0, 1, 2], n, p=[0.58, 0.38, 0.04])
    x["Teenhome"] = rng.choice([0, 1, 2], n, p=[0.50, 0.44, 0.06])
    dates = pd.date_range("2012-07-01", "2014-06-30")
    x["Dt_Customer"] = rng.choice(dates, n)
    x["Dt_Customer"] = pd.to_datetime(x.Dt_Customer).dt.strftime("%d-%m-%Y")
    x["Recency"] = rng.integers(0, 100, n)
    for col, scale in zip(["MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts", "MntSweetProducts", "MntGoldProds"], [300, 25, 160, 35, 25, 45], strict=True):
        x[col] = np.round(rng.exponential(scale, n)).astype(int)
    for col, scale in zip(["NumDealsPurchases", "NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases", "NumWebVisitsMonth"], [2, 4, 2, 5, 5], strict=True):
        x[col] = rng.poisson(scale, n)
    for col in ["AcceptedCmp3", "AcceptedCmp4", "AcceptedCmp5", "AcceptedCmp1", "AcceptedCmp2", "Complain"]:
        x[col] = (rng.random(n) < (0.01 if col == "Complain" else 0.07)).astype(int)
    x.loc[0:2, "Year_Birth"] = [1893, 1899, 1900]
    high_income = x.index[x.Income.notna()][0]
    x.loc[high_income, "Income"] = 666666.0
    x["Z_CostContact"] = 3
    x["Z_Revenue"] = 11
    logits = -2.9 + 1.3 * x[["AcceptedCmp1", "AcceptedCmp3", "AcceptedCmp4", "AcceptedCmp5"]].sum(axis=1) + 0.35 * np.log1p(x.MntWines) / 5 + rng.normal(0, 0.3, n)
    positive_ids = np.argsort(logits)[-int(round(n * 0.15)):]
    x[TARGET] = 0
    x.loc[positive_ids, TARGET] = 1
    x = x[RAW_COLUMNS]
    if path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        x.to_csv(destination, sep="\t", index=False)
    return x


def main() -> None:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Download public CC0 data or build a deterministic synthetic fixture")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--fixture", action="store_true")
    args = parser.parse_args()
    if args.download:
        path = download()
        logger.info("downloaded %s: sha256=%s", path, sha256(path))
    if args.fixture:
        frame = fixture()
        logger.info("fixture rows=%d prevalence=%.4f", len(frame), frame.Response.mean())


if __name__ == "__main__":
    main()
