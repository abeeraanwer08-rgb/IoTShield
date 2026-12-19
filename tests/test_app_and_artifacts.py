"""Smoke tests for the shipped models and the Streamlit pages.

They need the committed artifacts (models/, results/, data/demo/) and are
skipped when those are absent.
"""

import json

import pandas as pd
import pytest

from iotshield import config as C
from iotshield.detector import Detector

needs_artifacts = pytest.mark.skipif(
    not (C.REGISTRY_PATH.exists() and C.HOLDOUT_PATH.exists()
         and (C.RESULTS_DIR / "summary.csv").exists()),
    reason="run scripts/run_experiments.py and scripts/train_final.py first")


@needs_artifacts
def test_default_model_meets_edge_budget_and_holdout_accuracy():
    reg = json.loads(C.REGISTRY_PATH.read_text())
    det = Detector.load(C.MODELS_DIR / reg["default"])
    meta = next(m for m in reg["models"] if m["file"] == reg["default"])
    assert meta["size_kb"] <= C.EDGE_MAX_SIZE_KB
    assert meta["latency_ms"] <= C.EDGE_MAX_LATENCY_MS
    hold = pd.read_csv(C.HOLDOUT_PATH)
    res, rep, _ = det.predict(hold)
    acc = (res["attack_class"] == hold[C.GROUP_COL]).mean()
    assert rep.ok and acc > 0.85


@needs_artifacts
def test_every_registered_model_loads():
    reg = json.loads(C.REGISTRY_PATH.read_text())
    hold = pd.read_csv(C.HOLDOUT_PATH).head(20)
    for m in reg["models"]:
        det = Detector.load(C.MODELS_DIR / m["file"])
        res, _, _ = det.predict(hold)
        assert len(res) == 20, m["file"]


PAGES = ["views/dashboard.py", "views/single.py", "views/bulk.py", "views/replay.py",
         "views/compare.py", "views/explain.py", "views/logs.py"]


@needs_artifacts
@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_exceptions(page, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("IOTSHIELD_DB", str(tmp_path / "app.db"))
    at = AppTest.from_file(str(C.ROOT / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()
    at.switch_page(page)
    at.run()
    assert not at.exception, at.exception


@needs_artifacts
def test_single_prediction_flow_logs_a_row(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    db = tmp_path / "app.db"
    monkeypatch.setenv("IOTSHIELD_DB", str(db))
    at = AppTest.from_file(str(C.ROOT / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()
    at.switch_page("views/single.py")
    at.run()
    malicious = next(b for b in at.button if b.label == "Malicious sample")
    malicious.click().run()
    assert not at.exception
    assert at.session_state["last_pred"].verdict in ("Benign", "Malicious")
    from iotshield.logger import Logger
    assert Logger(db).stats()["total"] >= 1
