import joblib
import numpy as np
import pytest

from mkt.artifact import ModelBundle, validate_inference
from mkt.calibration import fit_calibrator
from mkt.pipeline import build_pipeline
from mkt.schema import MODEL_FEATURES
from mkt.splits import split_indices


def test_artifact_roundtrip_and_schema(frame, tmp_path):
    train, test = split_indices(frame)
    pipeline = build_pipeline("logistic", {"C": 1.0, "max_iter": 500}, "none", 42, n_jobs=1)
    pipeline.fit(frame.iloc[train], frame.Response.iloc[train])
    raw = pipeline.predict_proba(frame.iloc[train])[:, 1]
    calibrator = fit_calibrator(frame.Response.iloc[train].to_numpy(), raw, "sigmoid")
    bundle = ModelBundle(pipeline, calibrator, "sigmoid", 0.2, MODEL_FEATURES, {"fixture": True})
    path = tmp_path / "model.joblib"
    joblib.dump(bundle, path)
    loaded = joblib.load(path)
    assert loaded.predict_proba(frame.iloc[test]).shape == (len(test), 2)
    assert np.allclose(loaded.predict_proba(frame.iloc[test]).sum(axis=1), 1)
    assert loaded.score(frame.iloc[test]).columns.tolist() == ["ID", "score", "calibrated_probability", "contact", "decision"]
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_inference(frame.drop(columns=["Income"]))
