# Methodology and protocol

## Business decision

The model ranks customers for a finite contact budget. `Response=1` is acceptance of the last campaign, not revenue or incremental uplift. Prior campaign flags are assumed known at the scoring moment. `Recency` and `NumWebVisitsMonth` are assumed measured at `2014-07-01`; if deployment cannot guarantee that timing, retrain with point-in-time features.

## Split and grouping

- Outer test: stratified grouped 20% split, seed 42; among the five grouped folds, select the fold minimizing combined size and prevalence distance from the requested split.
- Group key: SHA-256 of all 28 non-ID columns. Identical 27-feature rows with conflicting labels are merged so feature-identical rows cannot cross partitions.
- Repeated grouped CV: 5 folds × seeds 42/43/44 for real data. Every fold asserts zero group overlap.
- Hyperparameters: two fixed trials per family/strategy; inner grouped 3-fold CV within each outer training fold. The search budget is 2 × 3 inner fits per outer fold. The final model is refit on outer training only after selection.

## Imbalance strategies

`none`, `class_weight='balanced'` (sample weights for GradientBoosting; scale_pos_weight for XGBoost), and `SMOTENC` are compared. SMOTENC is an `imblearn.pipeline.Pipeline` step between fold-local preprocessing and encoding/estimator. Nominal categories, flags, counts and derived flags are categorical; synthetic rows are checked for integer categories. SMOTENC ratio is 0.5 (minority:majority), k=5 capped by minority count.

## Feature treatment

- `Age = 2014 - Year_Birth`; `Customer_Tenure_Days = AS_OF_DATE - Dt_Customer`.
- Income is `log1p`, median-imputed in-fold, with `Income_Missing` indicator. Spending is `log1p`; robust scaling is fit in-fold.
- `Age_Anomaly` and `Income_Anomaly` flag implausible values but do not remove rows.
- `2n Cycle` maps to `Undergraduate`; `Alone/Absurd/YOLO` map to `Unknown`.
- One-hot encoding uses the most common Education (`Graduation`) and Marital (`Married`) as dropped references to avoid high dummy VIF from a rare reference.
- Aggregates are excluded when parts are retained: total spending, purchases, children, prior acceptance, and family size. `Avg_Spending_Per_Purchase` is excluded; its original denominator replacement affects six rows.

## Selection and uncertainty

AP is primary; ROC-AUC secondary. The highest fold mean AP is selected unless candidates are within 0.005, in which case OOF profit at 20% budget and then simplicity break ties. Bootstrap CIs resample customer groups (not rows) to preserve duplicate structure. The paired bootstrap compares the winner and runner-up on the same resampled groups. The runner-up is the next candidate by fold AP, excluding the winner.

## Calibration and threshold

Calibration methods (sigmoid and isotonic) are fitted on inner OOF predictions for each outer fold. The method with lower nested OOF Brier is selected. The final calibrator is fit on outer OOF raw predictions; test labels never enter calibration. Threshold maximizes OOF profit subject to 20% contact budget and 25% precision floor. The threshold is frozen and applied once to test. Realized test contact rate can differ; a hard production capacity should enforce top-k after scoring.

## Economics and fairness

Profit is `responders × margin − contacts × cost`. USD 3/11 are explicit scenario assumptions; the raw constants are not observed campaign economics. The 3×3 grid varies cost and margin at the frozen threshold. Fairness slices are descriptive by age, education, marital status and income quartile; no protected attributes are present and small groups are flagged.

## Explainability

XGBoost gain, grouped permutation importance on held-out rows, TreeSHAP and seed stability are reported. SHAP/gain are reference diagnostics for XGBoost, even when another family is selected; permutation is for the selected model. Importance rankings can disagree; they are associations, not causal effects.
