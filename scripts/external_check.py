"""Score the shipped detectors on further rows of the same dataset (CICIoT2023 test.csv).

This is NOT validation on an independent external dataset: the rows come from the same recordings.

    python scripts/external_check.py PATH_TO_FOLDER_OR_ZIP_WITH_test.csv

Rows whose 46 feature values also occur in the 150k development sample are
removed first, so every flow scored here is one no shipped model could have seen
in training (models were trained on rows of that sample). The result is written
to results/external_check.csv.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import warnings
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from iotshield import config as C  # noqa: E402
from iotshield.data import DataLoader  # noqa: E402
from iotshield.detector import Detector  # noqa: E402
from sklearn.metrics import (accuracy_score, confusion_matrix,  # noqa: E402
                             precision_recall_fscore_support)


def read_test(path: Path) -> pd.DataFrame:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.endswith("test.csv"))
            return pd.read_csv(io.BytesIO(z.read(name)))
    return pd.read_csv(path / "test.csv" if path.is_dir() else path)


def keys(df: pd.DataFrame) -> pd.Series:
    return pd.Series(map(tuple, df[C.FEATURES].round(6).to_numpy()), index=df.index)


def main() -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    args = ap.parse_args()

    ext = read_test(args.source)
    dev = DataLoader.load_sample()
    seen = set(keys(dev))
    fresh = ext[~keys(ext).isin(seen)].drop_duplicates(subset=C.FEATURES).reset_index(drop=True)
    fresh = DataLoader.add_targets(fresh)
    print(f"external test rows {len(ext):,} -> {len(fresh):,} after removing "
          f"{len(ext) - len(fresh):,} seen/duplicate rows")

    truth = fresh[C.GROUP_COL].map({c: i for i, c in enumerate(C.CLASSES_8)}).to_numpy()
    # Macro metrics average only the classes that have rows here. Web and
    # BruteForce have none: the development sample already holds every such row of
    # the source, so all of them were removed above.
    present = sorted(set(truth.tolist()))
    rows = []
    for m in json.loads(C.REGISTRY_PATH.read_text())["models"]:
        det = Detector.load(C.MODELS_DIR / m["file"])
        X, _ = det.validate(fresh)
        pred = det.pipeline.predict_proba(X).argmax(1)
        p, rc, f, _ = precision_recall_fscore_support(truth, pred, labels=present, average="macro",
                                                      zero_division=0)
        cm = confusion_matrix(truth, pred, labels=range(8))
        rows.append({"model": det.name, "features": m["feature_set"], "n_rows": len(fresh),
                     "classes_present": len(present), "accuracy": accuracy_score(truth, pred),
                     "precision_macro": p, "recall_macro": rc, "f1_macro": f,
                     "fpr": (cm[0].sum() - cm[0, 0]) / cm[0].sum()})
    out = pd.DataFrame(rows)
    out.to_csv(C.RESULTS_DIR / "external_check.csv", index=False)
    print(out[["model", "features", "accuracy", "f1_macro", "fpr"]].round(4).to_string(index=False))
    print("class support:", fresh[C.GROUP_COL].value_counts().to_dict())


if __name__ == "__main__":
    main()
