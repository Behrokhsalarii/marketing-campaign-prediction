# Acceptance and file/rule mapping

| Rule | Evidence | Status |
|---|---|---|
| R1 no fabricated metrics | `reports/metrics.json`, `reports/README_results.md`, generated README/model card | Implemented; two real runs byte-identical |
| R2 provenance/fixture | `data/SOURCE.md`, `data/raw/marketing_campaign.csv`, `scripts/make_fixture.py` | Implemented; fresh clone passed without raw CSV |
| R3 reproducibility | pinned requirements, `config/config.yaml`, `PYTHONHASHSEED`, fixed `AS_OF_DATE` and run timestamp | Implemented |
| R4 test once | `src/mkt/train.py`, `reports/split_manifest.csv`, `reports/test_predictions.csv` | Implemented |
| R5 grouped duplicates | `src/mkt/features.py`, `src/mkt/splits.py`, `reports/leakage_checks.json` | Implemented |
| R6 in-fold resampling | `src/mkt/pipeline.py`, `reports/tuning.json` | Implemented |
| R7 mixed-type SMOTENC | `SMOTE_CATEGORICAL` and tests | Implemented |
| R8 redundancy | `reports/redundancy.json`, rank/VIF tests | Implemented |
| R9 encoding | fold-local OneHotEncoder(drop='first') | Implemented |
| R10 business target | README, model card, `reports/metrics.json` | Implemented |
| R11 threshold/profit | `reports/threshold_sweep.csv`, `reports/profit_sensitivity.csv` | Implemented |
| R12 calibration | `reports/calibration.csv`, nested OOF, Brier/BSS/ECE | Implemented |
| R13 baselines | `reports/baselines.csv` at same realized contact count | Implemented |
| R14 feature timing | `docs/methodology.md`, fixed scoring moment | Implemented |
| R15 missing income | `reports/missing_income_comparison.csv` | Implemented |
| R16 outliers | `reports/anomalies.csv`, `reports/cleaning_report.json` | Implemented |
| R17 data quality | `reports/data_quality.csv`, `reports/anomalies.csv` | Implemented |
| R18 explainability | gain, permutation, SHAP, stability reports/figures | Implemented |
| R19 uncertainty | grouped bootstrap, paired bootstrap, fold SD | Implemented |
| R20 code quality | `src/mkt/`, ruff/mypy, explicit validation | Implemented |
| R21 tests | `tests/`, CI | 18 tests passed in 9.06 s locally; CI workflow provided |
| R22 production | artifact, CLI, FastAPI, Docker, CI | Artifact/CLI/API verified; Docker CLI unavailable locally (exit 127); workflow provided |
| R23 documentation | README, model card, methodology, limitations | Implemented |
| R24 causal honesty | explicit no uplift/ROI/causal claim | Implemented |

## Remaining exceptions

- No randomized holdout or actual cost/margin is available in the dataset; profit is a scenario, not ROI.
- The public dataset is historical and single-company; transfer to US/GCC operations is unvalidated.
- Docker build is attempted and recorded when a Docker daemon is available; a missing daemon is not hidden.
