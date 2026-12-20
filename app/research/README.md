# Research views (not part of the application)

These Streamlit pages were removed from the operational interface. They belong to the
academic report and are kept so the figures can be regenerated:

| File | Shows |
|---|---|
| `model_comparison.py` | accuracy against size and latency for every model, per-class recall, confusion matrices |
| `data_audit.py` | the checks from `scripts/audit.py` (overlap, duplicates, reproducibility, the IAT finding) |
| `explainability_global.py` | the old stand-alone explainability page (global feature importance) |

Run one on its own, from the repository root:

```bash
PYTHONPATH=app streamlit run app/research/model_comparison.py
```

(On Windows PowerShell: `$env:PYTHONPATH="app"; streamlit run app/research/model_comparison.py`.)
The same numbers are in `results/`, `docs/results_tables.md`, `docs/AUDIT.md` and `docs/figures/`.
Per-record explanations now live inside the application: see `app/explain_ui.py`.
