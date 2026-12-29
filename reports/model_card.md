# Model card — marketing campaign response

## Intended use

Rank customers for a finite contact budget. `Response=1` means acceptance of the last campaign; it is not revenue, uplift or causal effect. This is a historical, single-company observational model. It is not approved for autonomous decisions or for legal/credit/insurance use.

## Data and split

- Source: Kaggle Customer Personality Analysis, Akash Patel; CC0. See `data/SOURCE.md`.
- Rows: 2240; positives: 334; prevalence: 0.149107.
- Group key: SHA-256 of 28 non-ID columns; identical 27-feature conflicts are merged. Group overlap: 0.
- Test: 454 rows; training: 1786 rows; test evaluated once after selection/threshold/calibration freeze.
- Data vintage: 2012–2014; fixed `AS_OF_DATE=2014-07-01`.

## Model and decision

- Selected: `logistic / none`; params: `{"C": 1.0, "max_iter": 1000}`.
- Primary metric: average precision (AP); ROC-AUC secondary. Selection: highest fold AP, with a 0.005 materiality band and OOF profit/simplicity tie-breaks.
- Calibration: `sigmoid` fitted on nested OOF predictions; final calibrator fitted on training OOF only.
- Threshold: 0.233801; maximize OOF expected profit subject to 20% budget and 25% precision floor. Assumptions: contact cost USD 3, response margin USD 11 (scenario only; not measured ROI).

## Performance

- Locked-test AP: 0.5812, 95% CI [0.4578, 0.7064].
- Locked-test ROC-AUC: 0.8642, 95% CI [0.8104, 0.9097].
- Brier: 0.0856; Brier skill score: 0.3021.
- At frozen threshold: precision 0.4884; recall 0.6462; contacts 86; profit 204.00 under scenario assumptions.
- Paired AP difference vs runner-up: 0.0079, 95% CI [-0.0093, 0.0262], p=0.4020.
- Same-budget balanced logistic baseline: precision 0.5233, recall 0.6923, responders 45; selected-model precision 0.4884, recall 0.6462, responders 42. The selected model is not claimed superior when the baseline is better on the locked test.

## Fairness and limitations

- No protected attributes (gender, race, nationality) are present. Slices by age, education and marital status are descriptive, not legal fairness guarantees; small groups are flagged.
- No randomized holdout, campaign costs, revenue, uplift or causal effect are available. `Z_CostContact=3` and `Z_Revenue=11` are constant and are not used as model features.
- The dataset is historical and single-company. Transfer to US or GCC operations is a hypothesis, not measured; validate locally before use.
- Feature-identical rows with conflicting labels are retained and grouped; 19 groups (40 rows) are not silently deduplicated.

## Maintenance and next experiment

Monitor response prevalence, score calibration, contact rate, feature drift and slice performance. Refit only after a new time-ordered validation window. Next experiment: randomized holdout and incremental lift measurement with actual contact cost and margin; then compare against the prior-acceptance rule at equal budget.
