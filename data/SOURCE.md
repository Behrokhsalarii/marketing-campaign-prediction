# Data source and provenance

## Official source

- Dataset: **Customer Personality Analysis** (Kaggle).
- Uploader: **Akash Patel**; dataset provided by **Dr. Omar Romero-Hernandez**.
- URL: https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis
- Official download: https://www.kaggle.com/api/v1/datasets/download/imakash3011/customer-personality-analysis
- Licence: **CC0: Public Domain** (Kaggle dataset page). Redistribution is permitted; the exact raw CSV is committed.
- File: `data/raw/marketing_campaign.csv`; separator: tab (`\t`); encoding: UTF-8.
- SHA-256: `cd0affa36b1b981e80ba0e27767e9b3ab723f7a3dba948f722af81abc6b990ea`.
- Size: 220,188 bytes; 2,240 rows × 29 columns; 334 positive `Response` rows (14.9107%).
- Vintage: 2012–2014, single company; not a current US/GCC population sample.

## Download or place

The raw CSV is included. To re-download it without credentials:

```bash
python -m mkt.data --download
sha256sum data/raw/marketing_campaign.csv
```

Alternatively, place the official tab-separated file at `data/raw/marketing_campaign.csv`. `load_raw` checks the exact hash in `config/config.yaml`; a changed file fails explicitly.

## Schema and target

- `ID`: unique identifier; excluded from model features, retained for audit and deterministic tie-breaking.
- `Response`: binary acceptance of the **last** campaign (1 = accepted). It is not revenue, uplift, or a causal effect.
- `AcceptedCmp1..5`: acceptance flags for earlier campaigns. They are permitted only under the explicit assumption that they are known before the last campaign is scored.
- `Recency`: days since the last purchase; `NumWebVisitsMonth`: visits in the last month. The assumed scoring moment is `2014-07-01`; do not use this model if these fields are not available at that same point in time.
- `Z_CostContact=3` and `Z_Revenue=11`: constants. They are excluded from model features. USD 3 contact cost and USD 11 response margin are **scenario assumptions**, not observed campaign economics.

## Duplicates and conflicts

The raw file has 176 exact duplicate groups on all 28 non-ID columns (358 rows, 182 extra rows). It also has 193 feature-identical groups excluding ID and target (394 rows, 201 extra rows); 19 of those groups (40 rows) have conflicting `Response` labels. The split key is a hash of all 28 non-ID columns, then identical 27-feature conflicts are merged into one group. This preserves all rows and prevents identical features from crossing folds even when labels differ.

## Fixture and CI

`python scripts/make_fixture.py` generates `data/fixture/marketing_campaign.csv` with 600 rows, 90 positives, the same column order/dtypes and category levels, plus deterministic missing income/anomalies. The fixture is synthetic and must never be labeled as real data. CI can run without `data/raw/marketing_campaign.csv`.
