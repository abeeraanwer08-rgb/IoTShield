"""Score the shipped detectors on flows that were never part of the 150k development sample.

    python scripts/unseen_check.py PATH_TO_MIRROR_ZIP [--per-class 5000] [--seed 7]

The public CICIoT2023 mirror holds 7.85 M flow records. Only 150,000 of them went into the
development sample (the shipped models were trained on 120,000 rows of it and evaluated on the rest),
so the other ~7.7 M rows were never used for anything. This script streams the mirror, removes every row
whose 46 feature values also occur in the development sample, removes duplicates, keeps a random
sample of at most ``--per-class`` rows per class, and scores all shipped models.

Outputs
    results/unseen_check.csv          overall metrics per model
    results/unseen_per_class.csv      per-class precision / recall / F1 of the default model
    data/demo/unseen_flows.csv        a small labelled file (150 flows per class) to upload in the app

IMPORTANT: these are unseen *rows*, but they come from the same recording campaign as the training data.
This is not validation on an independent dataset; near-identical flows from the same capture can remain.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from iotshield import config as C  # noqa: E402
from iotshield.data import DataLoader  # noqa: E402
from iotshield.detector import Detector  # noqa: E402
from sklearn.metrics import (accuracy_score, confusion_matrix,  # noqa: E402
                             precision_recall_fscore_support)


def row_hash(df: pd.DataFrame) -> np.ndarray:
    return pd.util.hash_pandas_object(df[C.FEATURES].round(6), index=False).to_numpy()


def stream(zpath: Path, chunksize: int = 400_000):
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            if name.endswith(".csv"):
                with z.open(name) as fh:
                    yield from pd.read_csv(io.TextIOWrapper(fh, "utf-8"), chunksize=chunksize)


def main() -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zip", type=Path)
    ap.add_argument("--per-class", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    dev = DataLoader.load_sample()
    seen = np.unique(row_hash(dev))
    print(f"development sample: {len(dev):,} rows ({len(seen):,} distinct feature vectors)")

    keep: dict[str, pd.DataFrame] = {}
    total = dropped_seen = 0
    for chunk in stream(args.zip):
        total += len(chunk)
        chunk = chunk.replace([np.inf, -np.inf], np.nan).dropna(subset=C.FEATURES)
        h = row_hash(chunk)
        mask = ~np.isin(h, seen)
        dropped_seen += int((~mask).sum())
        chunk = DataLoader.add_targets(chunk[mask])
        chunk["_r"] = rng.random(len(chunk))
        for g, part in chunk.groupby(C.GROUP_COL):
            cur = pd.concat([keep[g], part]) if g in keep else part
            keep[g] = cur.nsmallest(args.per_class * 2, "_r")  # keep extra so duplicates can be dropped later
        print(f"  read {total:,} rows", end="\r")
    print(f"\nrows read {total:,}; removed as already in the development sample: {dropped_seen:,}")

    parts = []
    for g in C.CLASSES_8:
        if g not in keep:
            continue
        d = keep[g].drop_duplicates(subset=C.FEATURES).head(args.per_class)
        parts.append(d)
    fresh = pd.concat(parts).drop(columns="_r").reset_index(drop=True)
    print("unseen rows kept per class:", fresh[C.GROUP_COL].value_counts().to_dict())

    truth = fresh[C.GROUP_COL].map({c: i for i, c in enumerate(C.CLASSES_8)}).to_numpy()
    benign = fresh[C.GROUP_COL].eq(C.BENIGN).to_numpy()
    present = sorted(set(truth))
    rows, default_pred = [], None
    reg = json.loads(C.REGISTRY_PATH.read_text())
    for m in reg["models"]:
        det = Detector.load(C.MODELS_DIR / m["file"])
        res, _ = det.predict_matrix(fresh[C.FEATURES].to_numpy(dtype=float))
        pred = res["attack_class"].map({c: i for i, c in enumerate(C.CLASSES_8)}).to_numpy()
        p, r, f, _ = precision_recall_fscore_support(truth, pred, labels=present, average=None, zero_division=0)
        fa = float((pred[benign] != 0).mean()) if benign.any() else float("nan")
        det_rate = float((pred[~benign] != 0).mean())
        rows.append({"model": m["name"], "n_rows": len(fresh), "classes_present": len(present),
                     "accuracy": accuracy_score(truth, pred), "macro_precision": p.mean(),
                     "macro_recall": r.mean(), "macro_f1": f.mean(),
                     "attacks_flagged": det_rate, "false_alarm_rate": fa})
        if m.get("default"):
            default_pred = pred
        print(f"{m['name']:30s} acc {rows[-1]['accuracy']:.4f}  macroF1 {rows[-1]['macro_f1']:.4f}  "
              f"flagged {det_rate:.4f}  false alarms {fa:.4f}")
    pd.DataFrame(rows).to_csv(C.RESULTS_DIR / "unseen_check.csv", index=False)

    p, r, f, s = precision_recall_fscore_support(truth, default_pred, labels=list(range(8)), zero_division=0)
    cm = confusion_matrix(truth, default_pred, labels=list(range(8)))
    pd.DataFrame({"class": C.CLASSES_8, "flows": s, "precision": p, "recall": r, "f1": f}).to_csv(
        C.RESULTS_DIR / "unseen_per_class.csv", index=False)
    pd.DataFrame(cm, index=C.CLASSES_8, columns=C.CLASSES_8).to_csv(C.RESULTS_DIR / "unseen_confusion.csv")

    demo = pd.concat([d.sample(min(len(d), 150), random_state=args.seed)
                      for _, d in fresh.groupby(C.GROUP_COL)])
    demo = demo.sample(frac=1, random_state=args.seed).reset_index(drop=True)
    demo.to_csv(C.DEMO_DIR / "unseen_flows.csv", index=False)
    print(f"wrote {len(demo)} flows to data/demo/unseen_flows.csv")


if __name__ == "__main__":
    main()
