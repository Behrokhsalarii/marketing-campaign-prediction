# Baseline audit — commit 17fae2f

## Scope and evidence

- Repository baseline: `17fae2f` (`Add files via upload`). The public remote HEAD later deletes the original files; the rebuild branch preserves the audited baseline in Git history and archives the notebook.
- The actual notebook JSON has **43 cells: 28 code and 15 markdown**. The attached review says 22 code cells; this audit reports the actual file. All execution counts are `None` and all 43 cells have zero outputs in the baseline commit.
- The original notebook was executed verbatim on the real CC0 CSV with `jupyter nbconvert --execute`. It completed; the executed copy and full log are in `docs/audit/`. `python scripts/extract_audit.py` machine-extracts key baseline metrics to `docs/audit/audit_metrics.json`.
- Real file: `marketing_campaign.csv`, tab-separated, 2,240 rows × 29 columns, 334 responders (14.9107%), SHA-256 `cd0affa36b1b981e80ba0e27767e9b3ab723f7a3dba948f722af81abc6b990ea`.

## Reproduced baseline outputs

| Evidence | Observed value |
|---|---:|
| Cell 8: missing Income dropped | 24 rows; 2,216 remain |
| Cell 9: `df.duplicated()` including ID | 0; duplicate customer groups are not detected |
| Cell 16: age/income outlier filter | 4 rows removed; 2,212 remain |
| Cell 28: naive stratified split | 1,769 train / 443 test; 266 / 67 positives |
| Cell 30: SMOTE before CV | 266 → 1,503 positive-like rows; 1,237 synthetic; 50% prevalence |
| Cell 35: XGBoost GridSearchCV on pre-resampled train | `best_score_ = 0.9910`; parameters `learning_rate=0.05, max_depth=6, n_estimators=400, subsample=0.8` |
| Cell 37: tuned XGBoost test ROC-AUC | 0.9070 |
| Cell 37: tuned XGBoost precision/recall/F1 at 0.5 | 0.65 / 0.49 / 0.56 (rounded notebook output) |
| Cell 32: untuned GradientBoosting test ROC-AUC | 0.903719, higher than untuned XGBoost 0.897924 |

The attached review's reference values were not copied as results. The baseline rerun used XGBoost 2.1.4 and Python 3.13.18; the review's reference environment used XGBoost 3.5.0. The `use_label_encoder` warning was reproduced, and the original notebook suppresses warnings globally.

## Defects to eliminate

| ID | Severity | Cell/line evidence | Reproduced defect | Remediation |
|---|---|---|---|---|
| P0-1 | P0 | Cells 28–35 | SMOTE is fitted once before `GridSearchCV`; synthetic twins can cross folds and inflate CV to 0.9910 | SMOTENC inside each fold; target-shuffle sanity check |
| P0-2 | P0 | Cells 32, 35, 37, 41 | The same test is used for model comparison, tuning choice, final reporting and feature interpretation | Locked group-safe test; disjoint tuning/selection pools; final test once |
| P0-3 | P0 | Cell 9; 28 non-ID duplicate audit | `drop_duplicates()` includes ID; 176 groups/182 extra rows are missed | Hash feature-identical rows excluding ID and target for split safety; retain rows and group them |
| P0-4 | P0 | Cells 13, 16 | Age depends on the wall clock; 4 rows are deleted by fixed age/income thresholds | Fixed `AS_OF_DATE=2014-07-01`; preserve rows with explicit anomaly flags and robust transforms |
| P0-5 | P0 | Cell 13 | Aggregates are retained with their component columns; exact linear dependencies make coefficients unidentifiable | Drop aggregates from model features; keep components and prove full rank |
| P0-6 | P0 | Notebook JSON | 43 cells, zero outputs; README has no numeric results | Executed notebooks and generated reports with real metrics |
| P1-1 | P1 | Cell 26 | `LabelEncoder` imposes order on nominal categories | One-hot encoding inside fold with fixed schema categories |
| P1-2 | P1 | Cells 8, 11 | Missing Income is dropped; junk marital values are silently mapped to Single | Compare drop vs median+indicator; preserve junk as Unknown |
| P1-3 | P1 | Cells 32, 37 | Default 0.5, no PR-AUC, calibration, cost or capacity policy | OOF profit threshold, AP primary, calibration, lift/gain and cost sensitivity |
| P1-4 | P1 | Cell 42 and README | Claims that income/spending/prior acceptance are strongest without numerical support | Gain/permutation/SHAP and seed stability; every finding linked to reports |
| P2-1 | P2 | requirements.txt / repository tree | Unbounded dependencies, no source package, tests, CI, model artifact or API | Pinned environment, src layout, tests/CI, CLI/FastAPI/Docker, model card |

## Additional data finding not stated in the review

There are **193 feature-identical groups excluding ID and Response**, covering 394 rows and 201 extra rows. **19 groups (40 rows) have conflicting `Response` labels** (19 positive and 21 negative). Grouping by all 28 non-ID columns including `Response` would split those identical-feature rows by label and could still leak information. The rebuild therefore groups by the 27 feature columns excluding ID and target, retains all rows, and records the 28-column audit count separately.
