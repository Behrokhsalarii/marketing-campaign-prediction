"""Generate figure captions from machine-generated reports."""

import json
from pathlib import Path

import pandas as pd

root = Path(__file__).resolve().parents[1]
reports = root / "reports"
metrics = json.loads((reports / "metrics.json").read_text())
lift = pd.read_csv(reports / "lift_gain.csv")
cal = pd.read_csv(reports / "calibration.csv")
method = metrics["calibration"]["method"]
cal_row = cal[cal.method == method].iloc[0]
text = f"""# Figure captions

- `test_roc.png`: ROC discrimination on the locked test; ROC-AUC {metrics['test']['roc_auc']:.4f}. This is secondary to AP under imbalance.
- `test_pr.png`: Precision–recall trade-off on the locked test; AP {metrics['test']['average_precision']:.4f} versus prevalence {metrics['test']['prevalence']:.4f}.
- `calibration.png`: Nested OOF reliability; selected `{method}` Brier {cal_row.brier:.4f}, ECE {cal_row.ece:.4f}, BSS {cal_row.brier_skill_score:.4f}.
- `lift.png`: Top decile lift {lift.iloc[0].lift:.4f} and capture {lift.iloc[0].cumulative_capture:.4f}; this is historical ranking lift, not causal uplift.
- `profit_sensitivity.png`: Scenario profit per 1,000 at the frozen threshold; cost and margin are assumptions, not observed economics.
- `shap_beeswarm.png`: XGBoost TreeSHAP reference explanation; top feature `{metrics['explainability']['top_shap'][0]}` by mean absolute SHAP. Association, not causality.
- `shap_dependence_1.png` to `shap_dependence_3.png`: Dependence for `{metrics['explainability']['top_shap'][0]}`, `{metrics['explainability']['top_shap'][1]}`, `{metrics['explainability']['top_shap'][2]}`; effects are conditional on the fitted model and correlated features.
"""
(reports / "figure_captions.md").write_text(text)
print(reports / "figure_captions.md")
