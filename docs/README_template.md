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
- {{DATA_SUMMARY}}
- The group key hashes all 28 non-ID columns. Feature-identical rows with conflicting `Response` labels are merged into the same group to prevent hidden feature overlap. All rows are retained.
- Fixed `AS_OF_DATE=2014-07-01`; no wall-clock feature engineering. Income is log-transformed and median-imputed inside each fold with a missing indicator. Age/income anomalies are flagged, not deleted. `2n Cycle` is merged into `Undergraduate`; junk marital values are `Unknown`.
- Nominal categories are one-hot encoded inside a `ColumnTransformer`; no `LabelEncoder`. Flags and counts are categorical in SMOTENC. Aggregates are excluded when their components are retained; rank/VIF is reported.
- Repeated grouped CV: 5 folds × 3 seeds for real data. Each outer fold tunes a two-trial grid inside 3 grouped folds; all strategies are compared at the same outer folds. `none`, `class_weight='balanced'`, and in-fold `SMOTENC` are compared for five model families.
- The test is held out once, after selection, tuning, threshold and calibration are frozen. The model artifact is trained on the outer training partition only.

## Real results

{{RESULTS}}

The primary metric is **average precision (AP)** because the positive class is rare and the business objective is ranking under a contact budget. ROC-AUC is secondary. The 95% intervals use grouped customer bootstrap; repeated-fold SD is not a confidence interval. The paired comparison is against the runner-up, not a claim of universal superiority.

## Decision and economics

The threshold maximizes OOF expected profit subject to a 20% contact budget and 25% precision floor; ties use recall then the lower threshold. The scenario assumes USD 3 per contact and USD 11 margin per responder. These are explicit assumptions, not observed campaign economics; `Z_CostContact` and `Z_Revenue` are constant and excluded from features. The full sweep and 3×3 sensitivity grid are in `reports/`.

At the same test contact budget, the model is compared with a prior baseline, the one-line rule “contact customers with at least one prior campaign acceptance,” and balanced logistic regression. Tie-breaking among rule candidates uses prior acceptance count then ID; the prior baseline uses ID to make constant scores deterministic.

## Findings and limitations

- The baseline notebook’s {{BASELINE_CV}} CV ROC-AUC was reproduced only with SMOTE before CV; it is not an honest estimate. The rebuilt protocol uses in-fold sampling and grouped folds.
- The dataset is historical (2012–2014), single-company, observational, and contains {{ROWS}} customers. There is no randomized holdout, no actual campaign cost or revenue, and no causal/uplift claim is supported.
{{FINDINGS}}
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
