from pathlib import Path

import pandas as pd

from mkt.data import load_raw, quality
from mkt.schema import EDUCATION, MARITAL, RAW_COLUMNS


def test_fixture_schema(frame):
    assert frame.columns.tolist() == RAW_COLUMNS
    assert len(frame) == 600
    assert frame.Response.sum() == 90
    assert frame.Response.mean() == 0.15
    assert set(frame.Education.unique()) == set(EDUCATION)
    assert set(frame.Marital_Status.unique()) == set(MARITAL)
    assert frame.ID.is_unique
    assert frame.Income.isna().sum() > 0
    assert pd.api.types.is_integer_dtype(frame.Kidhome)


def test_real_contract_if_present():
    path = Path("data/raw/marketing_campaign.csv")
    if not path.exists():
        return
    data = load_raw(path, expected_hash="cd0affa36b1b981e80ba0e27767e9b3ab723f7a3dba948f722af81abc6b990ea")
    q = quality(data)
    assert data.columns.tolist() == RAW_COLUMNS
    assert q["rows"] == 2240
    assert q["target_counts"][1] == 334
    assert q["all_non_id_duplicate_groups"] == 176
    assert q["all_non_id_extra_rows"] == 182
