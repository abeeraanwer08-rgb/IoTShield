"""Make a blind test set from flows the models never saw.

    python scripts/make_blind_unseen.py PATH_TO_MIRROR_ZIP [--per-class 200] [--seed 11]

With --labelled it writes ONE file instead (features plus label, group and is_malicious columns), so the
Bulk CSV page can show the accuracy by itself. Use --name to choose the file name (default unseen_blind).

Writes two files to data/demo/:
    unseen_blind.csv       only the 46 feature columns, shuffled (upload this in Bulk CSV)
    unseen_blind_key.csv   the answers: row number, true label and class (keep this to yourself)

Rows are drawn from the public mirror, exclude every row of the 150k development sample, the demo
hold-out and unseen_flows.csv, and contain no duplicates. They come from the same recording campaign
as the training data (see docs/UNSEEN_TEST.md), so this is a test on unseen rows, not on another network.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from iotshield import config as C  # noqa: E402
from iotshield.data import DataLoader  # noqa: E402
from unseen_check import row_hash, stream  # noqa: E402

CLASSES = [c for c in C.CLASSES_8 if c not in ("Web", "BruteForce")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zip", type=Path)
    ap.add_argument("--per-class", type=int, default=200)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--name", default="unseen_blind", help="output file name without .csv")
    ap.add_argument("--labelled", action="store_true", help="write one labelled file instead of the blind pair")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    banned = [row_hash(DataLoader.load_sample())]
    out_names = {f"{args.name}.csv", f"{args.name}_key.csv"}
    for f in sorted(C.DEMO_DIR.glob("*.csv")):
        if f.name in out_names:
            continue
        head = pd.read_csv(f, nrows=1)
        if all(c in head.columns for c in C.FEATURES):  # skips key files and anything without the 46 features
            banned.append(row_hash(pd.read_csv(f)))
    banned = np.unique(np.concatenate(banned))

    keep: dict[str, pd.DataFrame] = {}
    for chunk in stream(args.zip):
        chunk = chunk.replace([np.inf, -np.inf], np.nan).dropna(subset=C.FEATURES)
        chunk = DataLoader.add_targets(chunk[~np.isin(row_hash(chunk), banned)])
        chunk["_r"] = rng.random(len(chunk))
        for g, part in chunk.groupby(C.GROUP_COL):
            if g in CLASSES:
                keep[g] = pd.concat([keep[g], part]).nsmallest(args.per_class * 3, "_r") if g in keep else part.nsmallest(args.per_class * 3, "_r")
    rows = [keep[g].drop_duplicates(subset=C.FEATURES).head(args.per_class) for g in CLASSES]
    df = pd.concat(rows).sample(frac=1, random_state=args.seed).reset_index(drop=True)
    if args.labelled:
        out = df[C.FEATURES].copy()
        out["label"], out["group"], out["is_malicious"] = df[C.LABEL_COL].values, df[C.GROUP_COL].values, df["is_malicious"].values
        out.to_csv(C.DEMO_DIR / f"{args.name}.csv", index=False)
    else:
        df[C.FEATURES].to_csv(C.DEMO_DIR / f"{args.name}.csv", index=False)
        key = pd.DataFrame({"row": np.arange(1, len(df) + 1), "label": df[C.LABEL_COL], "group": df[C.GROUP_COL],
                            "is_malicious": df["is_malicious"]})
        key.to_csv(C.DEMO_DIR / f"{args.name}_key.csv", index=False)
    print(f"wrote {len(df)} blind flows; per class: {df[C.GROUP_COL].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
