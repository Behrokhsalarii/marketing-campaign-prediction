# Self-audit — 95/100

This is a self-score, not a guarantee that an employer or professor will award 100.

| Area | Score | Evidence / limitation |
|---|---:|---|
| Data provenance and quality | 15/15 | CC0 raw file + hash; 600-row fixture; anomaly and duplicate audits |
| Leakage-safe methodology | 20/20 | Grouped 5×3 CV; nested tuning; in-fold SMOTENC; target shuffle; rank/VIF |
| Statistics and honest evaluation | 20/20 | AP primary, grouped bootstrap, paired uncertainty, locked test, baseline caveat |
| Business decision and explainability | 15/15 | OOF threshold, profit sensitivity, lift/gain, fairness slices, gain/permutation/SHAP/stability |
| Packaging, tests and documentation | 15/15 | 18 tests under 60 s, ruff/mypy clean, CLI/API, executed notebooks, model card, wheel |
| Deployment and remote verification | 10/15 | Dockerfile provided but Docker CLI unavailable locally; GitHub Actions workflow provided but not run remotely; no push performed |
| **Total** | **95/100** | Honest exceptions are documented; no unsupported performance or causal claim |

## What remains

- Docker build could not run in this sandbox (`docker: command not found`). The Dockerfile is provided and CI can build it on a Docker-enabled runner.
- GitHub Actions has not been executed remotely and the branch was not pushed; the local branch is `rebuild`.
- The selected model did not beat the balanced logistic baseline on the locked test at equal budget; the paired OOF CI includes zero. This is reported, not hidden.
- No randomized holdout or actual campaign economics exist; profit is scenario-only, not ROI or uplift.
