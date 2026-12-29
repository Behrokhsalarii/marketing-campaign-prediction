"""Fold-local imblearn pipelines and model factories."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from mkt.features import FeatureEngineer
from mkt.schema import CATEGORICAL, COUNTS, FLAGS, MODEL_FEATURES, NUMERIC

EDUCATION_LEVELS = ["Graduation", "Basic", "Master", "PhD", "Undergraduate"]
MARITAL_LEVELS = ["Married", "Together", "Single", "Divorced", "Widow", "Unknown"]
SMOTE_CATEGORICAL = CATEGORICAL + FLAGS + COUNTS + ["Income_Missing", "Age_Anomaly", "Income_Anomaly"]


class FoldPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self) -> None:
        self.ordinal_ = OrdinalEncoder(categories=[EDUCATION_LEVELS, MARITAL_LEVELS], handle_unknown="use_encoded_value", unknown_value=-1)
        self.imputer_ = SimpleImputer(strategy="median", add_indicator=False)

    def fit(self, X: pd.DataFrame, y: Any = None) -> FoldPreprocessor:
        self.ordinal_.fit(X[CATEGORICAL])
        self.imputer_.fit(X[["Income"]])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = X.copy()
        frame[CATEGORICAL] = self.ordinal_.transform(frame[CATEGORICAL])
        frame["Income"] = self.imputer_.transform(frame[["Income"]]).ravel()
        for col in SMOTE_CATEGORICAL:
            if col in frame:
                frame[col] = frame[col].astype(int)
        return frame[MODEL_FEATURES]


class AsFrame(BaseEstimator, TransformerMixin):
    def __init__(self, names: list[str]):
        self.names = names

    def fit(self, X: Any, y: Any = None) -> AsFrame:
        return self

    def transform(self, X: Any) -> pd.DataFrame:
        return pd.DataFrame(np.asarray(X), columns=self.names)


class SafeSMOTENC(SMOTENC):
    k_neighbors: int

    def fit_resample(self, X: Any, y: Any, **params: Any) -> tuple[Any, Any]:
        counts = np.bincount(np.asarray(y, dtype=int))
        if len(counts) < 2 or counts[1] < 2:
            return X, y
        self.k_neighbors = min(int(self.k_neighbors), int(counts[1]) - 1)
        if self.k_neighbors < 1:
            return X, y
        self.input_sizes_ = (len(y), int(counts[1]))
        result_X, result_y = super().fit_resample(X, y, **params)
        self.output_sizes_ = (len(result_y), int(np.sum(result_y)))
        if isinstance(result_X, pd.DataFrame):
            for col in SMOTE_CATEGORICAL:
                if col in result_X:
                    if not np.equal(result_X[col], np.round(result_X[col])).all():
                        raise AssertionError(f"SMOTENC generated fractional category: {col}")
        return result_X, result_y


class BalancedGradientBoosting(GradientBoostingClassifier):
    def __init__(self, n_estimators: int = 100, learning_rate: float = 0.05, max_depth: int = 2, min_samples_leaf: int = 5, random_state: int = 42, balanced: bool = False):
        super().__init__(n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=random_state)
        self.balanced = balanced

    def fit(self, X: Any, y: Any, sample_weight: Any = None, monitor: Any = None) -> BalancedGradientBoosting:
        if self.balanced and sample_weight is None:
            sample_weight = compute_sample_weight("balanced", y)
        return super().fit(X, y, sample_weight=sample_weight, monitor=monitor)


class BalancedXGB(XGBClassifier):
    def __init__(self, n_estimators: int = 150, max_depth: int = 3, learning_rate: float = 0.05, subsample: float = 0.8, colsample_bytree: float = 0.8, reg_lambda: float = 1.0, random_state: int = 42, n_jobs: int = 2, tree_method: str = "hist", eval_metric: str = "logloss", verbosity: int = 0, balanced: bool = False, scale_pos_weight: float | None = None):
        super().__init__(n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate, subsample=subsample, colsample_bytree=colsample_bytree, reg_lambda=reg_lambda, random_state=random_state, n_jobs=n_jobs, tree_method=tree_method, eval_metric=eval_metric, verbosity=verbosity, scale_pos_weight=scale_pos_weight)
        self.balanced = balanced

    def fit(self, X: Any, y: Any, **kwargs: Any) -> BalancedXGB:
        if self.balanced:
            pos = int(np.sum(y))
            neg = len(y) - pos
            self.set_params(scale_pos_weight=neg / pos if pos else 1.0)
        return super().fit(X, y, **kwargs)


def model_factory(name: str, params: dict[str, Any], strategy: str, seed: int, n_jobs: int = 2) -> Any:
    p = dict(params)
    if name == "logistic":
        return LogisticRegression(**p, class_weight="balanced" if strategy == "balanced" else None, random_state=seed, solver="liblinear")
    if name == "random_forest":
        return RandomForestClassifier(**p, class_weight="balanced" if strategy == "balanced" else None, random_state=seed, n_jobs=n_jobs)
    if name == "gradient_boosting":
        return BalancedGradientBoosting(**p, balanced=strategy == "balanced", random_state=seed)
    if name == "xgboost":
        return BalancedXGB(**p, balanced=strategy == "balanced", random_state=seed, n_jobs=n_jobs, tree_method="hist", eval_metric="logloss", verbosity=0)
    if name == "lightgbm":
        return LGBMClassifier(**p, class_weight="balanced" if strategy == "balanced" else None, random_state=seed, n_jobs=n_jobs, verbosity=-1, deterministic=True, force_col_wise=True)
    raise ValueError(f"Unknown model {name}")


def build_pipeline(name: str, params: dict[str, Any], strategy: str, seed: int, n_jobs: int = 2, smote_ratio: float = 0.5, k_neighbors: int = 5, as_of: str = "2014-07-01") -> Pipeline:
    cat_indices = [MODEL_FEATURES.index(c) for c in CATEGORICAL]
    scale_indices = [MODEL_FEATURES.index(c) for c in NUMERIC if c not in SMOTE_CATEGORICAL]
    encoder = ColumnTransformer([
        ("nominal", OneHotEncoder(categories=[list(range(len(EDUCATION_LEVELS))), list(range(len(MARITAL_LEVELS)))], drop="first", handle_unknown="ignore", sparse_output=False), cat_indices),
        ("scale", RobustScaler(), scale_indices),
        ("discrete", "passthrough", [MODEL_FEATURES.index(c) for c in NUMERIC if c in SMOTE_CATEGORICAL]),
    ], remainder="drop", sparse_threshold=0)
    sampler = SafeSMOTENC(categorical_features=[MODEL_FEATURES.index(c) for c in SMOTE_CATEGORICAL], sampling_strategy=smote_ratio, k_neighbors=k_neighbors, random_state=seed) if strategy == "smotenc" else "passthrough"
    return Pipeline([
        ("features", FeatureEngineer(as_of_date=as_of)),
        ("preprocess", FoldPreprocessor()),
        ("sampler", sampler),
        ("encode", encoder),
        ("names", AsFrame(encoded_names())),
        ("model", model_factory(name, params, strategy, seed, n_jobs)),
    ])


def encoded_names() -> list[str]:
    nominal = [f"Education_{c}" for c in EDUCATION_LEVELS[1:]] + [f"Marital_Status_{c}" for c in MARITAL_LEVELS[1:]]
    scaled = [c for c in NUMERIC if c not in SMOTE_CATEGORICAL]
    discrete = [c for c in NUMERIC if c in SMOTE_CATEGORICAL]
    return nominal + scaled + discrete


def transformed_names(pipeline: Pipeline) -> list[str]:
    return encoded_names()
