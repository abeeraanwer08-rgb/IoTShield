#!/usr/bin/env bash
# IoTShield launcher for Linux/macOS: ./run.sh [test|rebuild]
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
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
