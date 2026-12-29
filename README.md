# Marketing Campaign Response Prediction

Leakage-safe, grouped, cost-aware customer response prediction for a finite marketing contact budget. The target is `Response=1`: acceptance of the **last** campaign, not revenue, uplift, or causal effect. The project is designed for a retail/CRM team that must choose whom to contact when outreach capacity is limited. The decision framework is relevant to US and Arab/GCC employers, but transfer to those markets is not measured; local validation is required.

## Quickstart

Python 3.10–3.13; the reference environment is Python 3.13.18. Run from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e .
export PYTHONHASHSEED=42
export MPLCONFIGDIR=/tmp/mkt-mpl

# Real CC0 data is committed; optional re-download and hash verification:
python -m mkt.data --download
sha256sum data/raw/marketing_campaign.csv

# Full real run (nested grouped CV; writes reports/ and models/):
python -m mkt.train --config config/config.yaml

# Batch scoring (input is tab-separated by default when detected):
python -m mkt.predict --input data/raw/marketing_campaign.csv --output reports/scored.csv

# API:
uvicorn mkt.api:app --host 0.0.0.0 --port 8000
# POST /predict; GET /health

# Tests and static checks:
pytest
ruff check .
mypy src/mkt

# Offline synthetic smoke train (no real CSV required):
python scripts/make_fixture.py
python -m mkt.train --config config/fixture.yaml
```

Docker: `docker build -t marketing-response .` then `docker run -p 8000:8000 marketing-response`.

## Data and methodology

- Official Kaggle dataset: [Customer Personality Analysis](https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis), CC0; uploader Akash Patel; provided by Dr. Omar Romero-Hernandez. See [data/SOURCE.md](data/SOURCE.md) for hash and schema.
- 2,240 rows × 29 columns; 334 positives (14.9107%); 176 exact 28-column duplicate groups (182 extra rows); 19 feature-identical groups with conflicting labels.
- The group key hashes all 28 non-ID columns. Feature-identical rows with conflicting `Response` labels are merged into the same group to prevent hidden feature overlap. All rows are retained.
- Fixed `AS_OF_DATE=2014-07-01`; no wall-clock feature engineering. Income is log-transformed and median-imputed inside each fold with a missing indicator. Age/income anomalies are flagged, not deleted. `2n Cycle` is merged into `Undergraduate`; junk marital values are `Unknown`.
- Nominal categories are one-hot encoded inside a `ColumnTransformer`; no `LabelEncoder`. Flags and counts are categorical in SMOTENC. Aggregates are excluded when their components are retained; rank/VIF is reported.
- Repeated grouped CV: 5 folds × 3 seeds for real data. Each outer fold tunes a two-trial grid inside 3 grouped folds; all strategies are compared at the same outer folds. `none`, `class_weight='balanced'`, and in-fold `SMOTENC` are compared for five model families.
- The test is held out once, after selection, tuning, threshold and calibration are frozen. The model artifact is trained on the outer training partition only.

## Real results

| Family | Strategy | AP (fold mean ± SD) | ROC-AUC (fold mean ± SD) | AP 95% CI |
|---|---|---:|---:|---:|
| logistic | none | 0.6713 ± 0.0392 | 0.9079 ± 0.0177 | [0.6054, 0.7293] |
| logistic | balanced | 0.6654 ± 0.0477 | 0.9104 ± 0.0172 | [0.5918, 0.7253] |
| xgboost | none | 0.6621 ± 0.0515 | 0.9019 ± 0.0193 | [0.6016, 0.7219] |
| lightgbm | balanced | 0.6561 ± 0.0532 | 0.9021 ± 0.0164 | [0.6077, 0.7278] |
| xgboost | balanced | 0.6513 ± 0.0560 | 0.9002 ± 0.0190 | [0.5941, 0.7174] |
| lightgbm | none | 0.6437 ± 0.0485 | 0.9027 ± 0.0154 | [0.5945, 0.7157] |
| logistic | smotenc | 0.6372 ± 0.0376 | 0.8909 ± 0.0202 | [0.5673, 0.6968] |
| gradient_boosting | balanced | 0.6316 ± 0.0493 | 0.8886 ± 0.0190 | [0.5718, 0.6960] |
| gradient_boosting | none | 0.6265 ± 0.0615 | 0.8888 ± 0.0225 | [0.5690, 0.6975] |
| random_forest | balanced | 0.6256 ± 0.0670 | 0.8931 ± 0.0208 | [0.5760, 0.6921] |
| random_forest | none | 0.6126 ± 0.0662 | 0.8878 ± 0.0221 | [0.5637, 0.6815] |
| xgboost | smotenc | 0.6059 ± 0.0560 | 0.8827 ± 0.0206 | [0.5501, 0.6779] |
| lightgbm | smotenc | 0.6002 ± 0.0485 | 0.8856 ± 0.0161 | [0.5500, 0.6792] |
| gradient_boosting | smotenc | 0.5957 ± 0.0490 | 0.8742 ± 0.0241 | [0.5471, 0.6757] |
| random_forest | smotenc | 0.5756 ± 0.0551 | 0.8723 ± 0.0248 | [0.5241, 0.6531] |

**Locked test (one evaluation):** AP 0.5812 (95% CI [0.4578, 0.7064]); ROC-AUC 0.8642 (95% CI [0.8104, 0.9097]); Brier 0.0856; threshold 0.233801; precision 0.4884; recall 0.6462; contacted 86 / 454.

| Same-budget baseline | Contacts | Precision | Recall | Lift |
|---|---:|---:|---:|---:|
| prior | 86 | 0.1279 | 0.1692 | 0.8934 |
| rule | 86 | 0.3837 | 0.5077 | 2.6801 |
| logistic_balanced | 86 | 0.5233 | 0.6923 | 3.6547 |

**Paired AP vs runner-up:** 0.0079, 95% CI [-0.0093, 0.0262], p=0.4020. **Target-shuffle ROC-AUC:** 0.4706 ± 0.0279.

**Calibration:** `sigmoid`; raw OOF Brier 0.0785, calibrated OOF Brier 0.0786; calibrated OOF BSS 0.3860.

**Top decile:** lift 4.5552; capture 0.4615.

The primary metric is **average precision (AP)** because the positive class is rare and the business objective is ranking under a contact budget. ROC-AUC is secondary. The 95% intervals use grouped customer bootstrap; repeated-fold SD is not a confidence interval. The paired comparison is against the runner-up, not a claim of universal superiority.

## Decision and economics

The threshold maximizes OOF expected profit subject to a 20% contact budget and 25% precision floor; ties use recall then the lower threshold. The scenario assumes USD 3 per contact and USD 11 margin per responder. These are explicit assumptions, not observed campaign economics; `Z_CostContact` and `Z_Revenue` are constant and excluded from features. The full sweep and 3×3 sensitivity grid are in `reports/`.

At the same test contact budget, the model is compared with a prior baseline, the one-line rule “contact customers with at least one prior campaign acceptance,” and balanced logistic regression. Tie-breaking among rule candidates uses prior acceptance count then ID; the prior baseline uses ID to make constant scores deterministic.

## Findings and limitations

- The baseline notebook’s 0.9910 CV ROC-AUC was reproduced only with SMOTE before CV; it is not an honest estimate. The rebuilt protocol uses in-fold sampling and grouped folds.
- The dataset is historical (2012–2014), single-company, observational, and contains 2,240 customers. There is no randomized holdout, no actual campaign cost or revenue, and no causal/uplift claim is supported.
- The selected model contacted 86 test customers and captured 42 responders (precision 0.4884); the prior-acceptance rule captured 33 at the same budget (precision 0.3837).
- The balanced logistic baseline was not beaten at the locked-test budget: precision 0.5233 versus 0.4884; paired OOF AP CI [-0.0093, 0.0262] includes zero.
- On common nonmissing validation rows, imputation AP 0.6710 versus drop AP 0.6680; all 24 missing-income rows are retained with an indicator.
- XGBoost gain top feature `accepted_campaign_5` differs from selected-model permutation `recency_days` and XGBoost SHAP `recency_days`; mean seed stability Spearman 0.9504.
- Globally, the prior-acceptance rule selects 463 customers, with response rate 0.4060 and responder capture 0.5629.
- The encoded design is full rank (35/35); maximum VIF 8.3492.
- Calibration did not materially improve Brier: raw 0.078532 versus selected `sigmoid` 0.078550; BSS remains 0.3860.
- The original age/income filter would remove 4/2216 rows in 2026 (0.1805%), 110 in 2040 (4.9639%), and 563 in 2050 (25.4061%); the rebuild retains and flags them.
- Prior campaign acceptance is an association, not causal evidence; the model cannot show that contacting a customer causes incremental conversion.
- No protected attributes (gender, race, nationality) are available. Age, education and marital slices are descriptive; small groups are flagged, not silently “fixed.”
- The next experiment is a randomized holdout with actual cost/margin and incremental lift; then revalidate on a new time window and monitor calibration/drift.

## Artifacts and audit

- `reports/metrics.json`: machine-generated source of truth for all reported metrics.
- `reports/model_comparison.csv`, `reports/oof_predictions.csv`, `reports/threshold_sweep.csv`, `reports/calibration.csv`, `reports/lift_gain.csv`, `reports/baselines.csv`, `reports/profit_sensitivity.csv`, `reports/fairness.csv`.
- `reports/figures/`: ROC, PR, calibration, lift, profit sensitivity, SHAP beeswarm and top-three dependence plots.
- `reports/model_card.md`: intended use, data, limitations, metrics and monitoring.
- `reports/audit_before.md`: reproduced defects, cell evidence and baseline outputs; `docs/audit/` preserves the original and executed notebook.
- `models/model.joblib` and `models/model_metadata.json`: portable artifact, feature order, threshold, calibration, versions and hashes.
- `notebooks/01_eda.ipynb` and `notebooks/02_modeling.ipynb`: executed, thin showcases over `src/mkt/`.

## References

- Kaufman, Rosset, Perlich & Stitelman (2012), *Leakage in Data Mining*, ACM TKDD, [DOI 10.1145/2382577.2382579](https://doi.org/10.1145/2382577.2382579).
- Chawla et al. (2002), *SMOTE: Synthetic Minority Over-sampling Technique*, JAIR, [DOI 10.1613/jair.953](https://doi.org/10.1613/jair.953).
- Saito & Rehmsmeier (2015), *The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets*, PLOS ONE, [DOI 10.1371/journal.pone.0118432](https://doi.org/10.1371/journal.pone.0118432).
- Lundberg & Lee (2017), *A Unified Approach to Interpreting Model Predictions*, [arXiv:1705.07874](https://arxiv.org/abs/1705.07874).
