"""DataLoader: download, stream, clean and sample CICIoT2023; build labels and splits."""

from __future__ import annotations

import io
import json
import logging
import shutil
import ssl
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- allocation helpers
def allocate_equal(total: int, avail: dict[str, int]) -> dict[str, int]:
    """Split ``total`` as evenly as possible over keys, never exceeding ``avail``.

    Water-filling: classes that cannot fill their equal share give the shortfall
    to the others. Returns integers that sum to ``min(total, sum(avail))``.
    """
    remaining = min(total, sum(avail.values()))
    alloc = {k: 0 for k in avail}
    open_keys = [k for k in avail if avail[k] > 0]
    while remaining > 0 and open_keys:
        share = remaining // len(open_keys)
        if share == 0:  # hand out the last few rows one at a time
            for k in sorted(open_keys, key=lambda k: avail[k] - alloc[k], reverse=True)[:remaining]:
                alloc[k] += 1
            break
        for k in list(open_keys):
            give = min(share, avail[k] - alloc[k])
            alloc[k] += give
            remaining -= give
        open_keys = [k for k in open_keys if alloc[k] < avail[k]]
    return alloc


def allocate_with_floor(total: int, avail: dict[str, int], floor: int) -> dict[str, int]:
    """Split ``total`` over sub-types in proportion to availability, with a floor.

    Each sub-type first gets ``min(avail, floor)`` rows; the rest of ``total`` is
    shared in proportion to what each sub-type still has left (largest-remainder
    rounding, capped by availability).
    """
    total = min(total, sum(avail.values()))
    base = {k: min(v, floor) for k, v in avail.items()}
    if sum(base.values()) >= total:  # floors alone exceed the quota: scale them down
        return allocate_equal(total, base)
    alloc = dict(base)
    remaining = total - sum(alloc.values())
    while remaining > 0:
        spare = {k: avail[k] - alloc[k] for k in avail if avail[k] > alloc[k]}
        if not spare:
            break
        weight = sum(spare.values())
        exact = {k: remaining * v / weight for k, v in spare.items()}
        give = {k: min(int(np.floor(x)), spare[k]) for k, x in exact.items()}
        left = remaining - sum(give.values())
        order = sorted(spare, key=lambda k: exact[k] - np.floor(exact[k]), reverse=True)
        for k in order:
            if left <= 0:
                break
            if give[k] < spare[k]:
                give[k] += 1
                left -= 1
        for k, v in give.items():
            alloc[k] += v
        remaining = total - sum(alloc.values())
        if sum(give.values()) == 0:
            break
    return alloc


def sample_plan(label_counts: dict[str, int], total: int = C.SAMPLE_SIZE,
                floor: int = C.SUBTYPE_FLOOR) -> dict[str, int]:
    """Rows to draw for each of the 34 labels.

    Step 1 shares ``total`` evenly over the 8 groups (capped by what each group
    has). Step 2 shares each group's quota over its sub-types in proportion to
    their size, with a floor so that small sub-types such as DDoS-SlowLoris are
    not reduced to a handful of rows.
    """
    by_group: dict[str, dict[str, int]] = {g: {} for g in C.CLASSES_8}
    for lab, n in label_counts.items():
        by_group[DataLoader.to_group(lab)][lab] = n
    group_avail = {g: sum(d.values()) for g, d in by_group.items()}
    group_quota = allocate_equal(total, group_avail)
    plan: dict[str, int] = {}
    for g, subs in by_group.items():
        plan.update(allocate_with_floor(group_quota[g], subs, floor))
    return plan


# --------------------------------------------------------------------------- DataLoader
class DataLoader:
    """Everything that touches the dataset on disk.

    * ``download`` fetches the public mirror,
    * ``iter_chunks`` streams the raw CSVs (from the zip, a folder or one CSV),
    * ``build_sample`` draws the cleaned, stratified 150k-row sample in two passes
      without ever holding the 7.8M-row source in memory,
    * ``load_sample`` / ``make_splits`` serve the experiment scripts.
    """

    def __init__(self, source: str | Path | None = None, chunksize: int = 500_000):
        self.source = Path(source) if source else C.MIRROR_FILE
        self.chunksize = chunksize

    # ------------------------------------------------------------------ labels
    @staticmethod
    def to_group(label: str) -> str:
        try:
            return C.LABEL_TO_GROUP_CI[str(label).strip().lower()]
        except KeyError as exc:
            raise ValueError(f"Unknown CICIoT2023 label: {label!r}") from exc

    @classmethod
    def add_targets(cls, df: pd.DataFrame) -> pd.DataFrame:
        """Add the 8-way ``group`` and binary ``is_malicious`` columns."""
        out = df.copy()
        out[C.GROUP_COL] = out[C.LABEL_COL].map(cls.to_group)
        out[C.BINARY_COL] = (out[C.GROUP_COL] != C.BENIGN).astype(np.int8)
        return out

    # ------------------------------------------------------------------ cleaning
    @staticmethod
    def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
        """Remove rows with infinite or missing values and duplicate rows.

        Exact duplicates (features and label) keep one copy. Rows whose features
        are identical but whose labels disagree are ambiguous and are all dropped.
        """
        stats = {"rows_in": len(df)}
        feats = df[C.FEATURES].apply(pd.to_numeric, errors="coerce")
        df = df.assign(**{c: feats[c] for c in C.FEATURES})
        arr = df[C.FEATURES].to_numpy(dtype=float)
        inf_mask = np.isinf(arr).any(axis=1)
        nan_mask = np.isnan(arr).any(axis=1) | df[C.LABEL_COL].isna().to_numpy()
        stats["rows_inf"] = int(inf_mask.sum())
        stats["rows_nan"] = int((nan_mask & ~inf_mask).sum())
        df = df.loc[~(inf_mask | nan_mask)]

        before = len(df)
        df = df.drop_duplicates(subset=C.FEATURES + [C.LABEL_COL])
        stats["rows_duplicate"] = before - len(df)

        conflict = df.duplicated(subset=C.FEATURES, keep=False)
        stats["rows_label_conflict"] = int(conflict.sum())
        df = df.loc[~conflict].reset_index(drop=True)
        stats["rows_out"] = len(df)
        return df, stats

    # ------------------------------------------------------------------ raw access
    def download(self, url: str = C.MIRROR_URL, force: bool = False) -> Path:
        dest = self.source
        if dest.exists() and not force:
            log.info("Using cached %s", dest)
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        log.info("Downloading %s -> %s", url, dest)
        ctx = ssl.create_default_context()
        with urllib.request.urlopen(url, context=ctx) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, length=1 << 20)
        tmp.replace(dest)
        return dest

    def _csv_handles(self) -> Iterator[tuple[str, io.BufferedIOBase]]:
        src = self.source
        if src.suffix == ".zip":
            with zipfile.ZipFile(src) as z:
                for name in sorted(n for n in z.namelist() if n.endswith(".csv")):
                    with z.open(name) as fh:
                        yield name, fh
        elif src.is_dir():
            for p in sorted(src.rglob("*.csv")):
                with open(p, "rb") as fh:
                    yield p.name, fh
        else:
            with open(src, "rb") as fh:
                yield src.name, fh

    def iter_chunks(self, usecols: list[str] | None = None) -> Iterator[pd.DataFrame]:
        for name, fh in self._csv_handles():
            log.info("Reading %s", name)
            yield from pd.read_csv(fh, usecols=usecols, chunksize=self.chunksize,
                                   low_memory=False)

    def count_labels(self) -> dict[str, int]:
        counts: Counter = Counter()
        for chunk in self.iter_chunks(usecols=[C.LABEL_COL]):
            counts.update(chunk[C.LABEL_COL].value_counts().to_dict())
        return dict(counts)

    # ------------------------------------------------------------------ sampling
    def build_sample(self, total: int = C.SAMPLE_SIZE, seed: int = 42,
                     oversample: float = 1.6) -> tuple[pd.DataFrame, dict]:
        """Two-pass stratified sample of cleaned rows.

        Pass 1 counts labels. Pass 2 keeps each row with a label-specific
        probability (``oversample`` x the planned share), dropping inf/NaN rows on
        the way. The candidates are then de-duplicated and the final plan is drawn
        from what survived, so the result has exactly ``total`` clean rows.
        """
        rng = np.random.default_rng(seed)
        raw_counts = self.count_labels()
        first_plan = sample_plan(raw_counts, total)
        keep_p = {k: min(1.0, oversample * first_plan[k] / n) for k, n in raw_counts.items()}

        parts, inf_rows, nan_rows, seen = [], 0, 0, 0
        for chunk in self.iter_chunks():
            seen += len(chunk)
            arr = chunk[C.FEATURES].to_numpy(dtype=float)
            bad_inf = np.isinf(arr).any(axis=1)
            bad_nan = np.isnan(arr).any(axis=1) & ~bad_inf
            inf_rows += int(bad_inf.sum())
            nan_rows += int(bad_nan.sum())
            chunk = chunk.loc[~(bad_inf | bad_nan)]
            p = chunk[C.LABEL_COL].map(keep_p).fillna(0.0).to_numpy()
            parts.append(chunk.loc[rng.random(len(chunk)) < p])
        cand = pd.concat(parts, ignore_index=True)
        cand, cstats = self.clean(cand)

        avail = cand[C.LABEL_COL].value_counts().to_dict()
        plan = sample_plan(avail, total)
        picks = []
        for lab, n in plan.items():
            rows = cand.index[cand[C.LABEL_COL] == lab].to_numpy()
            picks.append(rng.choice(rows, size=n, replace=False))
        idx = np.concatenate(picks)
        rng.shuffle(idx)
        sample = self.add_targets(cand.loc[idx].reset_index(drop=True))
        sample[C.FEATURES] = sample[C.FEATURES].astype("float64")

        stats = {
            "source_rows": int(seen),
            "source_label_counts": {k: int(v) for k, v in raw_counts.items()},
            "source_rows_inf": inf_rows,
            "source_rows_nan": nan_rows,
            "candidate_rows": int(cstats["rows_in"]),
            "candidate_duplicates_removed": int(cstats["rows_duplicate"]),
            "candidate_label_conflicts_removed": int(cstats["rows_label_conflict"]),
            "sample_rows": int(len(sample)),
            "sample_label_counts": {k: int(v) for k, v in sorted(plan.items())},
            "sample_group_counts": sample[C.GROUP_COL].value_counts().to_dict(),
            "seed": seed,
        }
        return sample, stats

    # ------------------------------------------------------------------ processed data
    @staticmethod
    def save_sample(df: pd.DataFrame, path: Path = C.SAMPLE_PATH) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)
        return path

    @staticmethod
    def load_sample(path: Path = C.SAMPLE_PATH) -> pd.DataFrame:
        if not Path(path).exists():
            raise FileNotFoundError(
                f"{path} not found. Run `python scripts/prepare_data.py` first.")
        return pd.read_parquet(path)

    @staticmethod
    def make_splits(df: pd.DataFrame, seeds: list[int] = C.SEEDS,
                    test_size: float = C.TEST_SIZE) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """One stratified train/test split per seed, stratified on the 34-way label
        so every sub-type keeps its share on both sides."""
        idx = np.arange(len(df))
        return {
            s: tuple(np.sort(a) for a in train_test_split(
                idx, test_size=test_size, random_state=s, stratify=df[C.LABEL_COL]))
            for s in seeds
        }

    @staticmethod
    def save_splits(splits: dict[int, tuple[np.ndarray, np.ndarray]],
                    path: Path = C.SPLITS_PATH) -> Path:
        arrays = {}
        for s, (tr, te) in splits.items():
            arrays[f"train_{s}"] = tr
            arrays[f"test_{s}"] = te
        np.savez_compressed(path, **arrays)
        return path

    @staticmethod
    def load_splits(path: Path = C.SPLITS_PATH) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        z = np.load(path)
        seeds = sorted({int(k.split("_")[1]) for k in z.files})
        return {s: (z[f"train_{s}"], z[f"test_{s}"]) for s in seeds}

    @staticmethod
    def xy(df: pd.DataFrame, task: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Feature matrix, encoded target and class names for ``task``
        ('binary' or 'multiclass')."""
        X = df[C.FEATURES].to_numpy(dtype=np.float64)
        if task == "binary":
            return X, df[C.BINARY_COL].to_numpy(dtype=np.int64), list(C.CLASSES_2)
        if task == "multiclass":
            codes = {c: i for i, c in enumerate(C.CLASSES_8)}
            return X, df[C.GROUP_COL].map(codes).to_numpy(dtype=np.int64), list(C.CLASSES_8)
        raise ValueError(f"task must be 'binary' or 'multiclass', not {task!r}")

    @staticmethod
    def write_json(obj: dict, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj, indent=2, default=str))
