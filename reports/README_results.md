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
