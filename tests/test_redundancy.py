from mkt.features import redundant_aggregates
from mkt.pipeline import build_pipeline
from mkt.splits import split_indices
from mkt.train import rank_vif


def test_design_full_rank_and_vif(frame):
    train, _ = split_indices(frame)
    model = build_pipeline("logistic", {"C": 1.0, "max_iter": 500}, "none", 42, n_jobs=1)
    model.fit(frame.iloc[train], frame.Response.iloc[train])
    design = rank_vif(model, frame.iloc[train])
    assert design["rank"] == design["encoded_features"]
    assert design["max_vif"] < 10


def test_aggregate_identities_are_excluded(frame):
    result = redundant_aggregates(frame)
    assert set(result) == {"Total_Spending", "Total_Purchases", "Total_Children", "Total_Accepted_Campaigns", "Family_Size"}
    assert all(item["max_residual"] == 0 for item in result.values())
    assert all(item["design_rank"] < item["design_columns"] for item in result.values())
