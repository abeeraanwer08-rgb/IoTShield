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
         "views/compare.py", "views/explain.py", "views/logs.py", "views/audit.py"]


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


def test_severity_bands_follow_threat_score():
    import sys
    sys.path.insert(0, str(C.ROOT / "app"))
    import common
    cases = {0.0: "Clear", 0.19: "Clear", 0.20: "Low", 0.49: "Low", 0.50: "Medium",
             0.69: "Medium", 0.70: "High", 0.89: "High", 0.90: "Critical", 1.0: "Critical"}
    for score, name in cases.items():
        assert common.severity(score) == name, score
    assert list(common.severity_of([0.05, 0.95])) == ["Clear", "Critical"]


@pytest.mark.skipif(not (C.RESULTS_DIR / "audit.json").exists(), reason="run scripts/audit.py")
def test_audit_file_records_exact_reproduction():
    a = json.loads((C.RESULTS_DIR / "audit.json").read_text())
    assert {"split_rows", "reproduction", "mutual_information", "iat_structure"} <= set(a)
    rep = pd.read_csv(C.RESULTS_DIR / "audit_reproduction.csv")
    assert len(rep) == 30
    assert rep["max_abs_diff"].max() < 1e-9


@needs_artifacts
def test_bulk_demo_file_flow_adds_severity_column(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("IOTSHIELD_DB", str(tmp_path / "app.db"))
    at = AppTest.from_file(str(C.ROOT / "app" / "streamlit_app.py"), default_timeout=90)
    at.run()
    at.switch_page("views/bulk.py")
    at.run()
    at.toggle[0].set_value(True).run()
    assert not at.exception, at.exception
    assert len(at.dataframe) >= 1
    assert "severity" in at.dataframe[-1].value.columns


@needs_artifacts
def test_replay_start_and_reset(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("IOTSHIELD_DB", str(tmp_path / "app.db"))
    at = AppTest.from_file(str(C.ROOT / "app" / "streamlit_app.py"), default_timeout=90)
    at.run()
    at.switch_page("views/replay.py")
    at.run()
    assert not at.exception, at.exception
    labels = [b.label for b in at.button]
    assert any("Reset" in l for l in labels), labels
