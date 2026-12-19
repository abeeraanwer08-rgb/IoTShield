"""Export the deployable detectors used by the app.

Reads results/summary.csv, picks the default model by a fixed rule and saves
joblib bundles (pipeline + metadata) to models/, with models/registry.json.

Rule: 8-class task, all features available, compressed size <= 100 KB and median
single-flow latency <= 1 ms; highest mean macro-F1 over the 5 splits wins (ties:
smaller model). Every shippable model is exported at the winner's feature-set
size, plus the winner retrained without IAT (the IAT-free variant; see docs/AUDIT.md for why it is reported).

The pipelines are the split-0 models from the benchmark, i.e. trained on the
120,000 split-0 training rows; data/demo/holdout_traffic.csv comes from the
split-0 test rows, so the app only ever replays flows these models never saw.

    python scripts/train_final.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from iotshield import __version__  # noqa: E402
from iotshield import config as C  # noqa: E402
from iotshield.detector import Detector  # noqa: E402

PIPE_DIR = C.RESULTS_DIR / "_pipelines"
SHIP_MAX_KB = 2048  # the 100-tree forest (tens of MB) is not shipped


def slug(model: str, variant: str, features: str) -> str:
    return f"{model.lower()}__{features}__{variant}".replace("-", "_")


def pick_default(summ: pd.DataFrame) -> pd.Series:
    cand = summ[(summ.task == "multiclass") & (summ.variant == "all")
                & (summ.size_kb_mean <= C.EDGE_MAX_SIZE_KB)
                & (summ.latency_ms_median <= C.EDGE_MAX_LATENCY_MS)]
    if cand.empty:
        raise SystemExit("no configuration meets the edge budget")
    return cand.sort_values(["f1_macro_mean", "size_kb_mean"], ascending=[False, True]).iloc[0]


def metrics_of(row: pd.Series) -> dict:
    keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "fpr", "roc_auc"]
    out = {k: {"mean": float(row[f"{k}_mean"]), "std": float(row[f"{k}_std"])} for k in keys}
    out["per_class_recall"] = {c: float(row[f"recall[{c}]_mean"]) for c in C.CLASSES_8
                               if f"recall[{c}]_mean" in row}
    return out


def profile_of(row: pd.Series) -> dict:
    keys = ["size_kb_mean", "size_raw_kb_mean", "train_s_mean", "latency_ms_median",
            "latency_ms_p95", "throughput_per_s", "ram_model_kb", "ram_peak_single_kb"]
    return {k.removesuffix("_mean"): float(row[k]) for k in keys if k in row}


def main() -> None:
    summ = pd.read_csv(C.RESULTS_DIR / "summary.csv")
    tuning = json.loads((C.RESULTS_DIR / "tuning.json").read_text())
    best = pick_default(summ)
    feats = best["features"]
    print(f"default: {best['model']} ({feats}) macro-F1 {best.f1_macro_mean:.4f}, "
          f"{best.size_kb_mean:.1f} KB, {best.latency_ms_median:.3f} ms")

    rows = summ[(summ.task == "multiclass") & (summ.features == feats)
                & (((summ.variant == "all") & (summ.size_kb_mean <= SHIP_MAX_KB))
                   | ((summ.variant == "no_iat") & (summ.model == best["model"])))]
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for old in C.MODELS_DIR.glob("*.joblib"):
        old.unlink()
    registry = []
    for _, r in rows.iterrows():
        pipe = joblib.load(PIPE_DIR / f"multiclass__{r.variant}__{r.features}__{r.model}.joblib")
        is_default = r.model == best["model"] and r.variant == "all"
        label = r.model + (" (no IAT)" if r.variant == "no_iat" else "")
        tkey = f"multiclass|{r.variant}|{r.features}"
        hp = {k: {kk: vv for kk, vv in v.items() if kk != "grid"}
              for k, v in tuning.get(tkey, {}).items() if k == r.model}
        bundle = {
            "name": label,
            "model": r.model,
            "task": "multiclass",
            "variant": r.variant,
            "feature_set": r.features,
            "classes": list(C.CLASSES_8),
            "features": list(C.FEATURES),
            "selected_features": list(pipe.named_steps["select"].selected_names_),
            "pipeline": pipe,
            "metrics": metrics_of(r),
            "profile": profile_of(r),
            "tuning": hp.get(r.model, {}),
            "trained_on": "CICIoT2023 150k sample, split 0 training rows (120,000)",
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "iotshield_version": __version__,
            "default": bool(is_default),
        }
        fname = slug(r.model, r.variant, r.features) + ".joblib"
        path = Detector.save(bundle, C.MODELS_DIR / fname)
        registry.append({
            "file": fname, "name": label, "model": r.model, "variant": r.variant,
            "feature_set": r.features, "n_features": int(r.n_features_mean),
            "default": bool(is_default),
            "f1_macro": float(r.f1_macro_mean), "accuracy": float(r.accuracy_mean),
            "fpr": float(r.fpr_mean), "size_kb": float(r.size_kb_mean),
            "file_kb": path.stat().st_size / 1024,
            "latency_ms": float(r.latency_ms_median),
        })
        print(f"  saved {fname:55s} {path.stat().st_size / 1024:8.1f} KB on disk")
    registry.sort(key=lambda x: (not x["default"], x["variant"] != "all", -x["f1_macro"]))
    C.REGISTRY_PATH.write_text(json.dumps({"default": registry[0]["file"], "models": registry},
                                          indent=1))


if __name__ == "__main__":
    main()
