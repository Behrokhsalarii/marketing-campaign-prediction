from pathlib import Path

import numpy as np

from mkt.metrics import ranking_metrics
from mkt.pipeline import build_pipeline
from mkt.splits import split_indices


def test_seeded_predictions_are_identical(frame):
    train, test = split_indices(frame)
    params = {"C": 1.0, "max_iter": 500}
    first = build_pipeline("logistic", params, "none", 42, n_jobs=1)
    second = build_pipeline("logistic", params, "none", 42, n_jobs=1)
    first.fit(frame.iloc[train], frame.Response.iloc[train])
    second.fit(frame.iloc[train], frame.Response.iloc[train])
    np.testing.assert_array_equal(first.predict_proba(frame.iloc[test]), second.predict_proba(frame.iloc[test]))


def test_metrics_are_bitwise_repeatable(frame):
    score = np.linspace(0, 1, len(frame))
    first = ranking_metrics(frame.Response.to_numpy(), score)
    second = ranking_metrics(frame.Response.to_numpy(), score)
    assert first == second


def test_no_wall_clock_in_source():
    source = "\n".join(path.read_text() for path in Path("src/mkt").glob("*.py"))
    assert "datetime.now" not in source
    assert "date.today" not in source
