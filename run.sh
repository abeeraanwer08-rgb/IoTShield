#!/usr/bin/env bash
# IoTShield launcher for Linux/macOS: ./run.sh [test|rebuild]
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  # Python 3.12 or 3.13 is required (the saved models need scikit-learn 1.10.0)
  BASE=$(command -v python3.13 || command -v python3.12 || command -v python3)
  "$BASE" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' \
    || { echo "IoTShield needs Python 3.12 or 3.13; found: $("$BASE" -V)"; exit 1; }
  "$BASE" -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt
fi
PY=.venv/bin/python
case "${1:-app}" in
  test) exec $PY -m pytest ;;
  rebuild|app)
    if [ "${1:-app}" = rebuild ] || [ ! -f models/registry.json ]; then
      $PY scripts/prepare_data.py
      $PY scripts/run_experiments.py
      $PY scripts/train_final.py
      $PY scripts/make_figures.py
    fi
    exec .venv/bin/streamlit run app/streamlit_app.py ;;
  *) echo "usage: ./run.sh [test|rebuild]"; exit 1 ;;
esac
