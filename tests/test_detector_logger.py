import numpy as np
import pandas as pd
import pytest

from iotshield import config as C
from iotshield.detector import Detector, ValidationError
from iotshield.logger import Logger


@pytest.fixture
def det(tmp_path, tree_bundle):
    path = Detector.save(tree_bundle, tmp_path / "m.joblib")
    return Detector.load(path)


def test_predict_one_accepts_dict_series_and_array(det, frame):
    row = frame.iloc[0]
    p_dict = det.predict_one({f: row[f] for f in C.FEATURES})
    p_ser = det.predict_one(row)
    p_arr = det.predict_one(row[C.FEATURES].to_numpy(dtype=float))
    assert p_dict.attack_class == p_ser.attack_class == p_arr.attack_class
    assert p_dict.verdict in ("Benign", "Malicious")
    assert 0 <= p_dict.threat_score <= 1 and p_dict.latency_ms > 0
    assert sum(p_dict.probabilities.values()) == pytest.approx(1)
    assert p_dict.threat_score == pytest.approx(1 - p_dict.probabilities["Benign"])


def test_only_selected_features_are_required(det, frame):
    row = frame.iloc[0]
    minimal = {f: row[f] for f in det.selected}
    assert det.predict_one(minimal).attack_class
    missing = dict(minimal)
    missing.pop(det.selected[0])
    with pytest.raises(ValidationError):
        det.predict_one(missing)
    with pytest.raises(ValidationError):
        det.predict_one(np.zeros(5))


def test_validate_reports_problems(det, frame):
    df = frame.head(6)[C.FEATURES].copy()
    df = df.drop(columns=[f for f in C.FEATURES if f not in det.selected][:3])
    df[det.selected[0]] = df[det.selected[0]].astype(object)
    df.iloc[0, df.columns.get_loc(det.selected[0])] = "oops"
    df.iloc[1, df.columns.get_loc(det.selected[1])] = np.inf
    df["comment"] = "x"
    X, rep = det.validate(df)
    assert rep.ok and X.shape == (6, 46)
    assert rep.non_numeric_cells == {det.selected[0]: 1}
    assert rep.rows_with_missing == 1 and rep.rows_with_inf == 1
    assert len(rep.missing_optional) == 3 and rep.extra_columns == ["comment"]
    levels = [lvl for lvl, _ in rep.messages()]
    assert "warning" in levels and "error" not in levels


def test_predict_table_and_missing_required_column(det, frame):
    res, rep, ms = det.predict(frame.head(50))
    assert len(res) == 50 and ms > 0
    assert set(res.columns) == {"attack_class", "verdict", "threat_score", "confidence"}
    acc = (res["attack_class"].to_numpy() == frame.head(50)[C.GROUP_COL].to_numpy()).mean()
    assert acc > 0.9                                  # synthetic classes are separable
    with pytest.raises(ValidationError):
        det.predict(frame.head(5).drop(columns=[det.selected[0]]))


def test_tree_explanation_is_exact(det, frame):
    row = frame.iloc[100]
    ex = det.explain(row)
    p = det.predict_one(row)
    assert ex["predicted_class"] == p.attack_class
    assert ex["bias"] + ex["contributions"]["contribution"].sum() == pytest.approx(p.confidence)
    assert ex["path"][-1]["rule"] == "leaf" and ex["path"][0]["depth"] == 0
    assert all("feature" in step for step in ex["path"][:-1])


def test_forest_explanation_is_exact_and_has_tree_paths(forest_bundle, frame):
    det = Detector(forest_bundle)
    row = frame.iloc[200]
    ex = det.explain(row, tree_index=1)
    assert ex["bias"] + ex["contributions"]["contribution"].sum() == pytest.approx(ex["probability"])
    assert ex["path"] and ex["path"][-1]["rule"] == "leaf"


def test_non_tree_explanation_uses_occlusion(nb_bundle, frame):
    det = Detector(nb_bundle)
    ex = det.explain(frame.iloc[10], top=5)
    assert ex["method"].startswith("occlusion") and ex["path"] is None
    assert len(ex["contributions"]) == 5
    assert det.global_importance()["kind"].iloc[0] == "mutual information"


# --------------------------------------------------------------------------- logger
def test_logger_round_trip(tmp_path):
    log = Logger(tmp_path / "p.db")
    log.log(source="single", model="m", verdict="Malicious", attack_class="DDoS",
            threat_score=0.97, confidence=0.95, latency_ms=0.1, true_label="DDoS",
            features={"Rate": 1.0})
    res = pd.DataFrame({"verdict": ["Benign", "Malicious"], "attack_class": ["Benign", "Web"],
                        "threat_score": [0.1, 0.8], "confidence": [0.9, 0.8]})
    assert log.log_many(res, source="bulk", model="m", latency_ms=0.05,
                        true_labels=["Benign", "Benign"]) == 2
    s = log.stats()
    assert s["total"] == 3 and s["threats"] == 2
    assert s["threat_pct"] == pytest.approx(200 / 3)
    assert s["class_mix"] == {"DDoS": 1, "Benign": 1, "Web": 1}
    assert len(log.search(verdict="Malicious")) == 2
    assert len(log.search(text="Web")) == 1
    assert len(log.search(sources=["bulk"], attack_classes=["Web", "Benign"])) == 2
    assert len(log.search(since="2999-01-01")) == 0
    assert list(log.recent_alerts(1)["attack_class"]) == ["Web"]
    assert pd.api.types.is_datetime64_any_dtype(log.search()["ts"])
    assert Logger.to_csv(log.search()).decode().startswith("id,ts,source")
    log.clear()
    assert log.stats()["total"] == 0
