"""Extract machine-generated baseline metrics from the executed original notebook."""

import json
import re
from pathlib import Path

root = Path(__file__).resolve().parents[1]
notebook = json.loads((root / "docs/audit/original_executed.ipynb").read_text())
texts = []
for cell in notebook["cells"]:
    if cell["cell_type"] == "code":
        for output in cell.get("outputs", []):
            if output.get("output_type") == "stream":
                texts.append("".join(output.get("text", [])))
            if "text/plain" in output.get("data", {}):
                texts.append("".join(output["data"]["text/plain"]))
text = "\n".join(texts)

def number(pattern: str) -> float | None:
    match = re.search(pattern, text)
    return float(match.group(1)) if match else None

metrics = {
    "baseline_cv_roc_auc": number(r"Best CV ROC-AUC:\s*([0-9.]+)"),
    "baseline_test_roc_auc": number(r"ROC-AUC Score:\s*([0-9.]+)"),
    "baseline_train_rows": number(r"Train shape: \((\d+),"),
    "baseline_test_rows": number(r"Test shape: \((\d+),"),
    "baseline_smote_before_positive": number(r"Before SMOTE: \{0: \d+, 1: (\d+)\}"),
    "baseline_smote_after_positive": number(r"After SMOTE\s*: \{0: \d+, 1: (\d+)\}"),
}
(root / "docs/audit/audit_metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
print(json.dumps(metrics, indent=2, sort_keys=True))
