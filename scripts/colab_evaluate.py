"""Independent evaluation of the shipped IoTShield models (made for Google Colab, runs anywhere).

It loads every saved model from ``models/``, scores the held-out flows in
``data/demo/holdout_traffic.csv`` (flows that were never used for training) and writes
what it measured. Nothing is retrained and nothing is read from the stored result
tables: every number printed here is computed now, on this machine.

    python scripts/colab_evaluate.py                 # from the repository root
    python scripts/colab_evaluate.py --out colab_results

Outputs (in --out): results.json, model_comparison.csv, per_class_<model>.csv,
confusion_<model>.csv, noise_test.csv, and a text block ``REPORT_BLOCK.txt`` that
can be copied into a chat or a report.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import sklearn  # noqa: E402
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,  # noqa: E402
                             precision_recall_fscore_support)

from iotshield import config as C  # noqa: E402
from iotshield.detector import Detector, ValidationError  # noqa: E402

EXPECTED_SKLEARN = "1.10.0"
LABEL = "group"  # true 8-class label column in the held-out file


def weights_of(path: Path) -> str:
    """One line proving the file holds learned parameters."""
    est = Detector.load(path).model
    name = type(est).__name__
    if hasattr(est, "estimators_"):
        return f"{name}: {len(est.estimators_)} trees, {sum(e.tree_.node_count for e in est.estimators_):,} nodes"
    if hasattr(est, "tree_"):
        return f"{name}: {est.tree_.node_count:,} nodes"
    if hasattr(est, "coefs_"):
        return f"{name}: {sum(c.size for c in est.coefs_):,} weights, {est.n_iter_} epochs"
    if hasattr(est, "theta_"):
        return f"{name}: class means {est.theta_.shape}"
    return name


def evaluate(det: Detector, df: pd.DataFrame, y_true: np.ndarray, latency_rows: int = 300) -> dict:
    res, _, total_ms = det.predict(df)
    y_pred = res["attack_class"].to_numpy()
    benign = C.BENIGN
    true_att, pred_att = y_true != benign, y_pred != benign
    # latency: one flow at a time, as a gateway would score it
    recs = df.head(latency_rows).to_dict("records")
    for r in recs[:20]:                                  # warm-up
        det.predict_one(r)
    lat = np.array([det.predict_one(r).latency_ms for r in recs])
    labels = [c for c in det.classes]
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_class = pd.DataFrame({"class": labels, "support": s, "precision": p, "recall": r, "f1": f})
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred, labels=labels), index=labels, columns=labels)
    return {
        "n_flows": int(len(df)),
        "accuracy_8class": float(accuracy_score(y_true, y_pred)),
        "macro_f1_8class": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "accuracy_attack_vs_benign": float((true_att == pred_att).mean()),
        "attack_detection_rate": float(pred_att[true_att].mean()),       # recall of 'is an attack'
        "false_alarm_rate": float(pred_att[~true_att].mean()),           # benign flagged as attack
        "median_latency_ms": float(np.median(lat)),
        "p95_latency_ms": float(np.percentile(lat, 95)),
        "bulk_throughput_flows_per_s": float(len(df) / (total_ms / 1000.0)),
        "per_class": per_class, "confusion": cm,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="colab_results")
    ap.add_argument("--data", default=str(ROOT / "data/demo/holdout_traffic.csv"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    env = {
        "python": platform.python_version(), "platform": platform.platform(),
        "scikit_learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__,
        "joblib": joblib.__version__, "processor": platform.processor() or platform.machine(),
    }
    print("ENVIRONMENT", json.dumps(env))
    if sklearn.__version__ != EXPECTED_SKLEARN:
        print(f"WARNING: the models were saved with scikit-learn {EXPECTED_SKLEARN}; this is "
              f"{sklearn.__version__}. Loading may fail or give different numbers. "
              f"Run: pip install scikit-learn=={EXPECTED_SKLEARN}  and restart the runtime.")

    registry = json.loads((ROOT / "models/registry.json").read_text())
    df = pd.read_csv(a.data)
    y_true = df[LABEL].to_numpy()
    print(f"\nHELD-OUT FLOWS  {len(df):,} rows, {df.shape[1]} columns")
    print(df[LABEL].value_counts().to_string())

    # 1. the models contain learned parameters
    print("\n1) TRAINED PARAMETERS IN EACH SAVED MODEL")
    trained = {}
    for m in registry["models"]:
        trained[m["name"]] = weights_of(ROOT / "models" / m["file"])
    for k, v in trained.items():
        print(f"   {k:<28} {v}")

    # 2. accuracy of every model on flows it never saw
    print("\n2) ACCURACY OF EVERY MODEL ON THE HELD-OUT FLOWS")
    rows, detail = [], {}
    for m in registry["models"]:
        det = Detector.load(ROOT / "models" / m["file"])
        label = m["name"]
        ev = evaluate(det, df, y_true)
        detail[label] = (det, ev)
        rows.append({"model": label, "size_kb": round(m["size_kb"], 1),
                     "accuracy_8class": ev["accuracy_8class"], "macro_f1_8class": ev["macro_f1_8class"],
                     "accuracy_attack_vs_benign": ev["accuracy_attack_vs_benign"],
                     "attack_detection_rate": ev["attack_detection_rate"],
                     "false_alarm_rate": ev["false_alarm_rate"],
                     "median_latency_ms": ev["median_latency_ms"],
                     "p95_latency_ms": ev["p95_latency_ms"],
                     "bulk_flows_per_s": ev["bulk_throughput_flows_per_s"],
                     "stored_macro_f1_5_splits": m["f1_macro"]})
        ev["per_class"].to_csv(out / f"per_class_{m['file'].split('.')[0]}.csv", index=False)
        ev["confusion"].to_csv(out / f"confusion_{m['file'].split('.')[0]}.csv")
    table = pd.DataFrame(rows)
    table.to_csv(out / "model_comparison.csv", index=False)
    show = table.copy()
    for c in ["accuracy_8class", "macro_f1_8class", "accuracy_attack_vs_benign", "attack_detection_rate",
              "false_alarm_rate", "stored_macro_f1_5_splits"]:
        show[c] = (show[c] * 100).round(1)
    for c in ["median_latency_ms", "p95_latency_ms"]:
        show[c] = show[c].round(3)
    show["bulk_flows_per_s"] = show["bulk_flows_per_s"].round(0)
    print(show.to_string(index=False))

    default_name = next(m["name"] for m in registry["models"] if m["default"])
    det, ev = detail[default_name]
    print(f"\n3) DEFAULT MODEL ({default_name}): PER-CLASS RESULTS")
    pc = ev["per_class"].copy()
    for c in ["precision", "recall", "f1"]:
        pc[c] = (pc[c] * 100).round(1)
    print(pc.to_string(index=False))
    print("\n   Confusion matrix (rows = true class, columns = predicted class)")
    print(ev["confusion"].to_string())

    # 4. explanations add up to the model's own probability
    print("\n4) EXPLANATION CHECK (default model): bias + sum(contributions) must equal the probability")
    expl = []
    for cls in det.classes:
        sub = df[df[LABEL] == cls]
        if sub.empty:
            continue
        rec = sub.iloc[0].to_dict()
        ex = det.explain(rec)
        gap = abs(ex["bias"] + float(ex["contributions"]["contribution"].sum()) - ex["probability"])
        top = ex["contributions"].iloc[0]
        expl.append({"true_class": cls, "predicted": ex["predicted_class"], "probability": round(ex["probability"], 4),
                     "top_feature": top["feature"], "max_abs_gap": gap})
        print(f"   {cls:<10} predicted {ex['predicted_class']:<10} p={ex['probability']:.3f}  "
              f"top feature {top['feature']:<14} sum-gap {gap:.1e}")
    explain_ok = all(e["max_abs_gap"] < 1e-9 for e in expl)
    print("   ->", "all explanations add up exactly" if explain_ok else "MISMATCH FOUND")

    # 5. input validation
    print("\n5) INPUT VALIDATION")
    try:
        det.predict(df.drop(columns=[det.selected[0]]))
        validation_ok = False
    except ValidationError as e:
        validation_ok = True
        print("   missing column rejected with:", str(e)[:100])

    # 6. noise robustness
    print("\n6) NOISE TEST (default model, 3,001 held-out flows, fixed random seed)")
    print("   'spread' = standard deviation of that feature. Noise is added to the raw feature values.")
    rng = np.random.default_rng(0)
    feats = df[det.selected].astype(float)
    sd = feats.std().to_numpy()
    iat_col = np.array([f == "IAT" for f in det.selected])

    def noisy_scores(kind: str, level: float) -> dict:
        x = feats.to_numpy().copy()
        z = rng.normal(0, 1, x.shape)
        if kind == "all features, noise = level x spread":
            x = x + z * sd * level
        elif kind == "all features, relative jitter (x * (1 + level*N))":
            x = x * (1 + z * level)
        elif kind == "IAT only, noise = level x spread":
            x[:, iat_col] = x[:, iat_col] + z[:, iat_col] * sd[iat_col] * level
        elif kind == "all except IAT, noise = level x spread":
            x[:, ~iat_col] = x[:, ~iat_col] + z[:, ~iat_col] * sd[~iat_col] * level
        d2 = df.copy()
        d2[det.selected] = x
        res, _, _ = det.predict(d2)
        yp = res["attack_class"].to_numpy()
        return {"noise_type": kind, "level": level, "accuracy_8class": accuracy_score(y_true, yp),
                "macro_f1_8class": f1_score(y_true, yp, average="macro", zero_division=0),
                "attack_detection_rate": float((yp != C.BENIGN)[y_true != C.BENIGN].mean()),
                "false_alarm_rate": float((yp != C.BENIGN)[y_true == C.BENIGN].mean())}

    noise_rows = [noisy_scores("all features, noise = level x spread", 0.0)]
    for kind in ["all features, relative jitter (x * (1 + level*N))", "all features, noise = level x spread",
                 "IAT only, noise = level x spread", "all except IAT, noise = level x spread"]:
        for level in [0.01, 0.05, 0.10, 0.25]:
            noise_rows.append(noisy_scores(kind, level))
    nz = pd.DataFrame(noise_rows)
    nz.to_csv(out / "noise_test.csv", index=False)
    print((nz.assign(**{c: (nz[c] * 100).round(1) for c in nz.columns if c not in ("noise_type", "level")})).to_string(index=False))

    # 7. what the IAT feature does
    noiat = detail.get("RandomForest-small (no IAT)")
    iat_line = ""
    if noiat:
        iat_line = (f"With IAT {detail[default_name][1]['macro_f1_8class']*100:.1f}% macro-F1, without IAT "
                    f"{noiat[1]['macro_f1_8class']*100:.1f}%")
        print("\n7) IAT FEATURE:", iat_line)

    # report block
    n = len(df)
    d = ev
    lines = [
        "IOTSHIELD COLAB EVALUATION",
        f"environment: python {env['python']}, scikit-learn {env['scikit_learn']}, numpy {env['numpy']}, pandas {env['pandas']}",
        f"held-out flows: {n:,} ({int((y_true == C.BENIGN).sum())} benign, {int((y_true != C.BENIGN).sum())} attacks)",
        f"default model {default_name}: 8-class accuracy {d['accuracy_8class']*100:.2f}%, macro-F1 {d['macro_f1_8class']*100:.2f}%, "
        f"attack-vs-benign accuracy {d['accuracy_attack_vs_benign']*100:.2f}%, attack detection {d['attack_detection_rate']*100:.2f}%, "
        f"false alarms {d['false_alarm_rate']*100:.2f}%, median latency {d['median_latency_ms']:.3f} ms",
        "all models (8-class accuracy / macro-F1): " + "; ".join(
            f"{r['model']} {r['accuracy_8class']*100:.1f}/{r['macro_f1_8class']*100:.1f}" for r in rows),
        "default per-class recall: " + ", ".join(f"{r['class']} {r['recall']*100:.1f}" for _, r in ev["per_class"].iterrows()),
        f"explanations add up exactly: {explain_ok}; missing-column input rejected: {validation_ok}",
        "noise test 8-class accuracy (level 0 / 1% / 5% / 10% / 25%): " + " | ".join(
            f"{k}: " + " / ".join(f"{v*100:.1f}" for v in g["accuracy_8class"])
            for k, g in nz[nz["level"] > 0].groupby("noise_type", sort=False)) + f" (clean {nz['accuracy_8class'].iloc[0]*100:.1f})",
        iat_line,
        f"wall time {time.time()-t_start:.0f} s",
    ]
    block = "\n".join(l for l in lines if l)
    (out / "REPORT_BLOCK.txt").write_text(block + "\n")
    (out / "results.json").write_text(json.dumps({
        "environment": env, "trained_parameters": trained,
        "models": rows, "default": default_name,
        "default_per_class": ev["per_class"].to_dict("records"),
        "explanations": expl, "explanations_add_up": explain_ok, "validation_rejects_missing_column": validation_ok,
        "noise_test": nz.to_dict("records")}, indent=2, default=float))
    print("\n" + "=" * 70 + "\nREPORT BLOCK (copy everything between the lines and send it back)\n" + "=" * 70)
    print(block)
    print("=" * 70)
    print(f"files written to {out.resolve()}")


if __name__ == "__main__":
    main()
