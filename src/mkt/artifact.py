"""Portable model bundle and inference contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from mkt.calibration import apply_calibrator
from mkt.schema import COUNTS, FEATURE_COLUMNS, FLAGS, SPENDING


@dataclass
class ModelBundle:
    pipeline: Any
    calibrator: Any
    calibration_method: str
    threshold: float
    feature_columns: list[str]
    metadata: dict[str, Any]

    def raw_score(self, frame: pd.DataFrame) -> np.ndarray:
        validate_inference(frame)
        return self.pipeline.predict_proba(frame)[:, 1]

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        raw = self.raw_score(frame)
        calibrated = apply_calibrator(self.calibrator, raw, self.calibration_method)
        return np.column_stack([1 - calibrated, calibrated])

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(frame)[:, 1] >= self.threshold).astype(int)

    def score(self, frame: pd.DataFrame) -> pd.DataFrame:
        validate_inference(frame)
        raw = self.raw_score(frame)
        calibrated = apply_calibrator(self.calibrator, raw, self.calibration_method)
        contact = calibrated >= self.threshold
        ids = frame.ID.to_numpy() if "ID" in frame else np.arange(len(frame))
        return pd.DataFrame({"ID": ids, "score": raw, "calibrated_probability": calibrated, "contact": contact.astype(int), "decision": np.where(contact, "contact", "no_contact")})


def validate_inference(frame: pd.DataFrame) -> None:
    missing = [c for c in FEATURE_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if len(frame) == 0:
        raise ValueError("Input must contain at least one row")
    for col in ["Year_Birth", "Income", "Recency", *SPENDING, *COUNTS, *FLAGS]:
        values = pd.to_numeric(frame[col], errors="coerce")
        if col != "Income" and values.isna().any():
            raise ValueError(f"{col} must be numeric and non-null")
        if (values < 0).any():
            raise ValueError(f"{col} must be non-negative")
        if col in FLAGS and not values.dropna().isin([0, 1]).all():
            raise ValueError(f"{col} must be 0 or 1")
        if col in COUNTS and not np.equal(values.dropna(), np.round(values.dropna())).all():
            raise ValueError(f"{col} must be an integer count")
    if pd.to_datetime(frame.Dt_Customer, format="%d-%m-%Y", errors="coerce").isna().any():
        raise ValueError("Dt_Customer must use DD-MM-YYYY")
    if frame.Education.isna().any() or frame.Marital_Status.isna().any():
        raise ValueError("Education and Marital_Status must not be null")
