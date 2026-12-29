import numpy as np

from mkt.config import load_config
from mkt.evaluate import target_shuffle_auc
from mkt.features import group_ids
from mkt.pipeline import SMOTE_CATEGORICAL, build_pipeline
from mkt.splits import cv_indices, split_indices


def test_group_split_and_cv_no_overlap(frame):
    groups = group_ids(frame)
    train, test = split_indices(frame)
    assert set(groups[train]).isdisjoint(set(groups[test]))
    for seed in [42, 43, 44]:
        for tr, va in cv_indices(frame, 5, seed):
            assert set(groups[tr]).isdisjoint(set(groups[va]))


def test_pipeline_does_not_use_validation_target(frame):
    train, test = split_indices(frame)
    model = build_pipeline("logistic", {"C": 1.0, "max_iter": 500}, "none", 42, n_jobs=1)
    model.fit(frame.iloc[train], frame.Response.iloc[train])
    changed = frame.iloc[test].copy()
    changed["Response"] = 1 - changed["Response"]
    assert np.array_equal(model.predict_proba(frame.iloc[test]), model.predict_proba(changed))


def test_conflicting_labels_are_same_group(frame):
    copy = frame.iloc[[0, 0]].copy().reset_index(drop=True)
    copy.loc[1, "ID"] = 999999
    copy.loc[1, "Response"] = 1 - copy.loc[0, "Response"]
    assert len(set(group_ids(copy))) == 1


def test_smotenc_inside_fold_and_discrete(frame):
    train, _ = split_indices(frame)
    model = build_pipeline("logistic", {"C": 1.0, "max_iter": 500}, "smotenc", 42, n_jobs=1)
    model.fit(frame.iloc[train], frame.Response.iloc[train])
    sampler = model.named_steps["sampler"]
    assert sampler.input_sizes_[0] == len(train)
    assert sampler.output_sizes_[0] > sampler.input_sizes_[0]
    assert set(SMOTE_CATEGORICAL) >= {"AcceptedCmp1", "Kidhome", "NumWebPurchases"}
    assert sampler.categorical_features


def test_target_shuffle_auc_near_chance(frame):
    cfg = load_config("config/fixture.yaml")
    cfg["split"]["cv_folds"] = 5
    cfg["split"]["cv_seeds"] = [42, 43, 44]
    result = target_shuffle_auc(frame, cfg)
    assert 0.47 <= result["mean"] <= 0.53
