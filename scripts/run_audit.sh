#!/usr/bin/env bash
set -euo pipefail
ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"
ln -sf data/raw/marketing_campaign.csv marketing_campaign.csv
cp docs/audit/original_notebook.ipynb Marketing_Campaign_Prediction.ipynb
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mkt-mpl PYTHONHASHSEED=42 jupyter nbconvert --to notebook --execute Marketing_Campaign_Prediction.ipynb --output-dir docs/audit --output original_executed.ipynb --ExecutePreprocessor.timeout=1800 > docs/audit/verbatim.log 2>&1
rm Marketing_Campaign_Prediction.ipynb marketing_campaign.csv
