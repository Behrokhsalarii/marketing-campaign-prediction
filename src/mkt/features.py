"""Leakage-safe feature engineering and group assignment."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from mkt.schema import FEATURE_COLUMNS, MODEL_FEATURES, SPENDING


class FeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, as_of_date: str = "2014-07-01", age_min: int = 18, age_max: int = 100):
        self.as_of_date = as_of_date
        self.age_min = age_min
        self.age_max = age_max

    def fit(self, X: pd.DataFrame, y: Any = None) -> FeatureEngineer:
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = X.copy()
        as_of = pd.Timestamp(self.as_of_date)
        date = pd.to_datetime(frame.Dt_Customer, format="%d-%m-%Y", errors="coerce")
        if date.isna().any():
            raise ValueError("Dt_Customer must be parseable in %d-%m-%Y format")
        frame["Age"] = as_of.year - frame.Year_Birth
        frame["Customer_Tenure_Days"] = (as_of - date).dt.days
        frame["Age_Anomaly"] = ((frame.Age < self.age_min) | (frame.Age > self.age_max)).astype(int)
        frame["Income"] = pd.to_numeric(frame.Income, errors="coerce")
        frame["Income_Missing"] = frame.Income.isna().astype(int)
        frame["Income_Anomaly"] = (frame.Income > 200000).astype(int)
        frame["Education"] = frame.Education.replace({"2n Cycle": "Undergraduate"})
        frame["Marital_Status"] = frame.Marital_Status.replace({"Alone": "Unknown", "Absurd": "Unknown", "YOLO": "Unknown"})
        frame["Education"] = frame.Education.fillna("Unknown")
        frame["Marital_Status"] = frame.Marital_Status.fillna("Unknown")
        frame["Income"] = np.log1p(frame.Income.clip(lower=0))
        for c in SPENDING:
            frame[c] = np.log1p(frame[c].clip(lower=0))
        return frame[MODEL_FEATURES]


def group_ids(frame: pd.DataFrame) -> np.ndarray:
    """Hash all 28 non-ID columns; merge identical features with conflicting labels."""
    columns = FEATURE_COLUMNS + (["Response"] if "Response" in frame else [])
    values = frame[columns].astype(object).where(pd.notna(frame[columns]), "__NA__").astype(str)
    hashes = [hashlib.sha256(json.dumps(row, sort_keys=False, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest() for row in values.itertuples(index=False, name=None)]
    feature_keys = [tuple(row) for row in values[FEATURE_COLUMNS].itertuples(index=False, name=None)]
    canonical: dict[tuple, str] = {}
    for key, digest in zip(feature_keys, hashes, strict=True):
        canonical[key] = min(canonical.get(key, digest), digest)
    return np.asarray([canonical[key] for key in feature_keys])


def redundant_aggregates(frame: pd.DataFrame) -> dict[str, Any]:
    result = {}
    totals = {
        "Total_Spending": SPENDING,
        "Total_Purchases": ["NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases"],
        "Total_Children": ["Kidhome", "Teenhome"],
        "Total_Accepted_Campaigns": ["AcceptedCmp1", "AcceptedCmp2", "AcceptedCmp3", "AcceptedCmp4", "AcceptedCmp5"],
    }
    for name, cols in totals.items():
        total = frame[cols].sum(axis=1)
        result[name] = {"components": cols, "identity": f"{name} = sum({', '.join(cols)})", "max_residual": float(np.max(np.abs(total - frame[cols].sum(axis=1)))), "design_rank": int(np.linalg.matrix_rank(np.column_stack([np.ones(len(frame)), frame[cols].to_numpy(), total.to_numpy()]))), "design_columns": len(cols) + 2}
    partner = frame.Marital_Status.isin(["Married", "Together"]).astype(int)
    family = frame.Kidhome + frame.Teenhome + 1 + partner
    result["Family_Size"] = {"components": ["Kidhome", "Teenhome", "Marital_Status=Married/Together"], "identity": "Family_Size = Kidhome + Teenhome + 1 + partner", "max_residual": float(np.max(np.abs(family - (frame.Kidhome + frame.Teenhome + 1 + partner)))), "design_rank": int(np.linalg.matrix_rank(np.column_stack([np.ones(len(frame)), frame.Kidhome, frame.Teenhome, partner, family]))), "design_columns": 5}
    return result
