"""Build thin, executable notebooks from source cells."""

from pathlib import Path

import nbformat as nbf

root = Path(__file__).resolve().parents[1]
folder = root / "notebooks"
folder.mkdir(exist_ok=True)

setup = """from pathlib import Path
import os
ROOT = Path.cwd() if (Path.cwd() / 'data').exists() else Path.cwd().parent
os.chdir(ROOT)
print('Workspace:', ROOT)"""

eda = nbf.v4.new_notebook(cells=[
    nbf.v4.new_markdown_cell("# 01 — Data audit and exploratory analysis\n\nThe target is acceptance of the last campaign (`Response=1`). This notebook is a thin showcase over `src/mkt/`; it does not train or tune models."),
    nbf.v4.new_code_cell(setup),
    nbf.v4.new_code_cell("""import pandas as pd
from mkt.data import fixture, load_raw, quality
path = ROOT / 'data/raw/marketing_campaign.csv'
frame = load_raw(path) if path.exists() else fixture(path=None)
q = quality(frame)
print({'rows': q['rows'], 'columns': q['columns'], 'positives': q['target_counts'][1], 'prevalence': q['prevalence'], 'source': 'real CC0' if path.exists() else 'synthetic fixture'})
pd.DataFrame(q['anomalies'])"""),
    nbf.v4.new_code_cell("""pd.DataFrame({'Education': frame.Education.value_counts(), 'Marital_Status': frame.Marital_Status.value_counts()})"""),
    nbf.v4.new_code_cell("""pd.DataFrame(q['outlier_sensitivity'])"""),
    nbf.v4.new_code_cell("""import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
frame.Response.value_counts().sort_index().plot.bar(ax=ax[0], color=['#9AA6B2', '#137C83'])
ax[0].set(title='Last-campaign acceptance is imbalanced', xlabel='Response', ylabel='Rows')
frame.Income.plot.hist(ax=ax[1], bins=30, color='#137C83')
ax[1].set(title='Income is skewed; log transform and anomaly flag are used', xlabel='Income', ylabel='Rows')
fig.tight_layout()"""),
    nbf.v4.new_markdown_cell("## Audit takeaway\n\nExact non-ID duplicates are retained and grouped; feature-identical rows with conflicting labels are merged into the same group. The raw file is not silently deduplicated. Missing income and extreme ages are retained with explicit treatment; no wall-clock age is used."),
])

modeling = nbf.v4.new_notebook(cells=[
    nbf.v4.new_markdown_cell("# 02 — Grouped model comparison and decision layer\n\nThis notebook reads machine-generated reports. Reproduce them with `PYTHONHASHSEED=42 python -m mkt.train --config config/config.yaml`. The held-out test is evaluated once by the training command, not by this notebook."),
    nbf.v4.new_code_cell(setup),
    nbf.v4.new_code_cell("""import json
import pandas as pd
metrics = json.loads((ROOT / 'reports/metrics.json').read_text())
print('Selected:', metrics['selection']['model'], metrics['selection']['strategy'])
print('Test AP:', metrics['test']['average_precision'], 'ROC-AUC:', metrics['test']['roc_auc'])
print('Threshold:', metrics['threshold']['threshold'], 'Calibration:', metrics['calibration']['method'])
pd.read_csv(ROOT / 'reports/model_comparison.csv')"""),
    nbf.v4.new_code_cell("""pd.read_csv(ROOT / 'reports/baselines.csv')"""),
    nbf.v4.new_code_cell("""pd.read_csv(ROOT / 'reports/calibration.csv').groupby('method').first()[['brier', 'brier_skill_score', 'ece', 'calibration_in_large']]"""),
    nbf.v4.new_code_cell("""pd.read_csv(ROOT / 'reports/lift_gain.csv')"""),
    nbf.v4.new_code_cell("""pd.read_csv(ROOT / 'reports/fairness.csv')"""),
    nbf.v4.new_code_cell("""from IPython.display import Image, display
for name in ['test_pr.png', 'calibration.png', 'lift.png', 'profit_sensitivity.png', 'shap_beeswarm.png']:
    path = ROOT / 'reports/figures' / name
    if path.exists():
        display(Image(filename=str(path)))"""),
    nbf.v4.new_markdown_cell("## Interpretation\n\nAP is primary because the positive class is rare and the decision is ranking under a finite budget. The test is locked; baseline comparisons use the same realized contact count. Profit is a scenario calculation, not measured ROI or causal uplift."),
])

for name, notebook in [("01_eda.ipynb", eda), ("02_modeling.ipynb", modeling)]:
    nbf.write(notebook, folder / name)
    print(folder / name)
