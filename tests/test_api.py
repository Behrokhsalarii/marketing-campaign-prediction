import joblib
from fastapi.testclient import TestClient

from mkt.api import app
from mkt.artifact import ModelBundle
from mkt.calibration import fit_calibrator
from mkt.pipeline import build_pipeline
from mkt.schema import MODEL_FEATURES
from mkt.splits import split_indices


def test_api_contract_and_missing_income(frame, tmp_path, monkeypatch):
    train, _ = split_indices(frame)
    pipeline = build_pipeline("logistic", {"C": 1.0, "max_iter": 500}, "none", 42, n_jobs=1)
    pipeline.fit(frame.iloc[train], frame.Response.iloc[train])
    raw = pipeline.predict_proba(frame.iloc[train])[:, 1]
    calibrator = fit_calibrator(frame.Response.iloc[train].to_numpy(), raw, "sigmoid")
    bundle = ModelBundle(pipeline, calibrator, "sigmoid", 0.2, MODEL_FEATURES, {"model_key": "fixture"})
    path = tmp_path / "model.joblib"
    joblib.dump(bundle, path)
    monkeypatch.setenv("MKT_MODEL", str(path))
    client = TestClient(app)
    row = frame.iloc[0].drop(labels=["Response"]).to_dict()
    row["Income"] = None
    response = client.post("/predict", json=row)
    assert response.status_code == 200
    assert set(response.json()) == {"ID", "score", "calibrated_probability", "contact", "decision"}
    expected = bundle.score(frame.iloc[[0]].assign(Income=None)).iloc[0]
    assert abs(response.json()["calibrated_probability"] - expected.calibrated_probability) < 1e-12
    bad = client.post("/predict", json={"ID": 1})
    assert bad.status_code == 422
    assert client.get("/health").status_code == 200
