import numpy as np
import pandas as pd
import pytest

from iotshield.evaluation import Evaluator
from iotshield.models import MODEL_NAMES, ModelTrainer, PREP_METHOD
from iotshield.profiling import Profiler


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_every_model_trains_and_predicts(name, xy):
    X, y, classes = xy
    trainer = ModelTrainer(n_jobs=1, params={"RandomForest": {"n_estimators": 5},
                                             "MLP": {"max_iter": 30}})
    pipe, secs = trainer.fit(trainer.build(name, k=10), X, y)
    proba = pipe.predict_proba(X[:7])
    assert proba.shape == (7, len(classes)) and np.allclose(proba.sum(axis=1), 1)
    assert secs > 0
    assert pipe.named_steps["prep"].method == PREP_METHOD[name]
    assert len(pipe.named_steps["select"].selected_) == 10


def test_strip_drops_training_state_without_changing_predictions(xy):
    import warnings
    X, y, _ = xy
    trainer = ModelTrainer(n_jobs=1, params={"MLP": {"max_iter": 40}})
    pipe = trainer.build("MLP")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(X, y)
    before = pipe.predict_proba(X)
    from iotshield.models import compressed_size_kb
    size_before = compressed_size_kb(pipe)
    ModelTrainer.strip(pipe)
    assert pipe.named_steps["model"]._optimizer is None
    assert np.allclose(before, pipe.predict_proba(X))
    assert compressed_size_kb(pipe) < size_before


def test_tune_picks_params_inside_the_size_budget(xy):
    X, y, _ = xy
    trainer = ModelTrainer(n_jobs=1)
    rep = trainer.tune(X, y, k=10, scores=None, seed=0, max_size_kb=100)
    assert "ccp_alpha" in trainer.params["DecisionTree-pruned"]
    rf = rep["RandomForest-small"]
    assert rf["size_kb"] <= 100
    assert trainer.params["RandomForest-small"]["n_estimators"] == rf["n_estimators"]


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        ModelTrainer().make_model("SVM")


# --------------------------------------------------------------------------- evaluator
def test_benign_fpr_and_macro_fpr_from_known_confusion():
    ev = Evaluator(["Benign", "A", "B"])
    cm = np.array([[90, 6, 4],    # 10 of 100 benign flagged as attacks
                   [5, 45, 0],
                   [0, 0, 50]])
    assert ev.benign_fpr(cm) == pytest.approx(0.10)
    # class A: FP = 6, TN = 200 - 50 - 51 + 45 = 144
    fpr_a = 6 / 150
    fpr_b = 4 / 150
    fpr_benign = 5 / 100
    assert ev.macro_ovr_fpr(cm) == pytest.approx(np.mean([fpr_benign, fpr_a, fpr_b]))


def test_evaluate_perfect_and_binary_auc():
    ev = Evaluator(["Benign", "Malicious"])
    y = np.array([0, 0, 1, 1, 1])
    score = np.array([[0.9, 0.1], [0.8, 0.2], [0.3, 0.7], [0.2, 0.8], [0.1, 0.9]])
    m = ev.evaluate(y, score.argmax(1), score)
    assert m["accuracy"] == 1 and m["f1_macro"] == 1 and m["fpr"] == 0 and m["roc_auc"] == 1
    assert m["recall[Malicious]"] == 1
    curves = ev.roc_curves(y, score)
    assert list(curves) == ["Malicious"] and curves["Malicious"]["auc"] == 1


def test_evaluate_multiclass_has_per_class_recall(xy):
    _, y, classes = xy
    ev = Evaluator(classes)
    pred = y.copy()
    pred[y == 3] = 0                      # every Recon flow missed
    m = ev.evaluate(y, pred)
    assert m["recall[Recon]"] == 0 and m["recall[DDoS]"] == 1
    assert m["confusion"].shape == (8, 8)


def test_aggregate_mean_and_std():
    runs = pd.DataFrame({"model": ["a", "a", "b", "b"], "seed": [0, 1, 0, 1],
                         "f1": [0.8, 0.9, 0.5, 0.5]})
    agg = Evaluator.aggregate(runs, ["model"])
    a = agg.set_index("model").loc["a"]
    assert a["f1_mean"] == pytest.approx(0.85) and a["f1_std"] == pytest.approx(0.0707, abs=1e-4)
    assert a["n_splits"] == 2
    assert Evaluator.fmt(0.85, 0.0707) == "85.00 ± 7.07"


# --------------------------------------------------------------------------- profiler
def test_profiler_reports_every_measure(tree_bundle, xy):
    X, _, _ = xy
    p = Profiler(n_single=20, n_warmup=2, n_batch=500, batch_repeats=1).profile(
        tree_bundle["pipeline"], X)
    for k in ["size_kb", "size_raw_kb", "ram_model_kb", "latency_ms_median", "latency_ms_p95",
              "throughput_per_s", "ram_peak_single_kb", "ram_peak_batch_kb"]:
        assert p[k] > 0, k
    assert p["size_kb"] <= p["size_raw_kb"]
    assert p["latency_ms_p95"] >= p["latency_ms_median"]
    assert Profiler.machine()["threads_used_for_inference"] == 1
