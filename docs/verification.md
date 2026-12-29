# Verification commands

Run from repository root with `PYTHONHASHSEED=42` and `MPLCONFIGDIR=/tmp/mkt-mpl`.

```bash
pip install -r requirements-dev.txt
pip install -e .
ruff check .
mypy src/mkt
pytest
python scripts/make_fixture.py
python -m mkt.train --config config/fixture.yaml
python -m mkt.train --config config/config.yaml
jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb --output-dir /tmp/mkt-notebooks --output 01_eda_executed.ipynb
jupyter nbconvert --to notebook --execute notebooks/02_modeling.ipynb --output-dir /tmp/mkt-notebooks --output 02_modeling_executed.ipynb
python -m build --wheel
docker build -t marketing-response .
```

Real output tails and command results are recorded in `reports/verification.txt` after execution. The audit command is `bash scripts/run_audit.sh`; the original notebook is preserved in `docs/audit/` and its executed copy is committed.
