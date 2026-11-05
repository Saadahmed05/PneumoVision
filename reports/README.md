# reports/

Generated artifacts (git-ignored):

- `figures/` — dataset exploration plots (`python -m src.data_loader --validate --explore`)
- `<model>/history.csv`, `training_curves.png`, `training_config.json` — from `src.train`
- `<model>/metrics.json`, `confusion_matrix.png`, `roc_curve.png`, `pr_curve.png`, `predictions.csv` — from `src.evaluate` (test split only)

The Streamlit "Model Performance" page reads `reports/*/metrics.json`. Nothing here is hand-written.
