# Figure captions

- `test_roc.png`: Locked-test ROC-AUC 0.8642; secondary to AP under imbalance.
- `test_pr.png`: Locked-test AP 0.5812 versus prevalence 0.1432.
- `calibration.png`: Nested OOF `sigmoid` Brier 0.0786, ECE 0.0214, BSS 0.3860.
- `lift.png`: Top-decile lift 4.5552 and capture 0.4615; historical ranking lift, not causal uplift.
- `profit_sensitivity.png`: Scenario profit per 1,000 at the frozen threshold; cost and margin are assumptions, not observed economics.
- `shap_beeswarm.png`: XGBoost reference TreeSHAP; top feature `recency_days` by mean absolute SHAP; association, not causality.
- `shap_dependence_1.png` to `shap_dependence_3.png`: Dependence for `recency_days`, `customer_tenure_days`, `spend_meat_products`; conditional on the fitted model and correlated features.
