import subprocess
import sys

import joblib
import pandas as pd

from mkt.artifact import ModelBundle
from mkt.calibration import fit_calibrator
from mkt.pipeline import build_pipeline
from mkt.schema import MODEL_FEATURES
from mkt.splits import split_indices


def test_cli_scores_and_rejects_schema(frame, tmp_path):
    train, _ = split_indices(frame)
    pipeline = build_pipeline("logistic", {"C": 1.0, "max_iter": 500}, "none", 42, n_jobs=1)
    pipeline.fit(frame.iloc[train], frame.Response.iloc[train])
    raw = pipeline.predict_proba(frame.iloc[train])[:, 1]
    calibrator = fit_calibrator(frame.Response.iloc[train].to_numpy(), raw, "sigmoid")
    bundle = ModelBundle(pipeline, calibrator, "sigmoid", 0.2, MODEL_FEATURES, {})
    model = tmp_path / "model.joblib"
    joblib.dump(bundle, model)
    source = tmp_path / "input.csv"
    frame.head(3).to_csv(source, sep="\t", index=False)
    output = tmp_path / "scored.csv"
    command = [sys.executable, "-m", "mkt.predict", "--input", str(source), "--output", str(output), "--model", str(model)]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    scored = pd.read_csv(output)
    assert scored.columns.tolist() == ["ID", "score", "calibrated_probability", "contact", "decision"]
    assert len(scored) == 3
    frame.head(3).drop(columns=["Income"]).to_csv(source, sep="\t", index=False)
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode != 0
    assert "Missing required columns: Income" in result.stderr
