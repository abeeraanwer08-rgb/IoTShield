"""Build the cleaned, stratified 150k-row CICIoT2023 sample and the 5 seeded splits.

    python scripts/prepare_data.py                 # download the mirror (~500 MB) if needed
    python scripts/prepare_data.py --source PATH   # use a local zip, CSV or folder of CSVs

Outputs
    data/processed/ciciot2023_sample150k.parquet   the sample (46 features + labels)
    data/processed/splits.npz                      train/test indices for seeds 0-4
    data/demo/holdout_traffic.csv                  unseen rows (split-0 test set) for the app
    results/data_summary.json                      counts and cleaning statistics
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from iotshield import config as C  # noqa: E402
from iotshield.data import DataLoader  # noqa: E402


def make_holdout(df: pd.DataFrame, test_idx, n: int = 3000, seed: int = 7) -> pd.DataFrame:
    """Unseen flows for the app: drawn from the split-0 test set, in proportion
    to the sample's class mix, in random order."""
    test = df.iloc[test_idx]
    frac = min(1.0, n / len(test))
    parts = [g.sample(max(1, round(len(g) * frac)), random_state=seed)
             for _, g in test.groupby(C.GROUP_COL)]
    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--source", type=Path, default=None,
                    help="local zip / CSV / folder (default: download the mirror)")
    ap.add_argument("--size", type=int, default=C.SAMPLE_SIZE)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    loader = DataLoader(args.source)
    if args.source is None:
        loader.download()
    t0 = time.time()
    sample, stats = loader.build_sample(total=args.size, seed=args.seed)
    stats["build_seconds"] = round(time.time() - t0, 1)
    DataLoader.save_sample(sample)

    splits = DataLoader.make_splits(sample)
    DataLoader.save_splits(splits)
    hold = make_holdout(sample, splits[0][1])
    C.DEMO_DIR.mkdir(parents=True, exist_ok=True)
    hold.to_csv(C.HOLDOUT_PATH, index=False)

    stats["holdout_rows"] = len(hold)
    stats["split_sizes"] = {s: {"train": len(tr), "test": len(te)} for s, (tr, te) in splits.items()}
    DataLoader.write_json(stats, C.RESULTS_DIR / "data_summary.json")
    print(sample[C.GROUP_COL].value_counts().to_string())
    print(f"saved {len(sample):,} rows -> {C.SAMPLE_PATH}")


if __name__ == "__main__":
    main()
