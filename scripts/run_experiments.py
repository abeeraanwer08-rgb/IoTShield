"""Run the full IoTShield benchmark.

Grid: 2 tasks (binary, 8-class) x 2 feature variants (all features, IAT excluded)
x 4 feature-set sizes (46/45, top-20, top-15, top-10 by mutual information)
x 6 models x 5 seeded stratified splits. Every model sees the same splits and,
within a split, the same MI ranking.

Phases
  0. mutual information per (task, split)                      -> results/mi_scores.csv
  1. tune the pruned tree and the small forest on an inner
     validation split of split 0's training rows                -> results/tuning.json
  2. train + evaluate every configuration on every split        -> results/runs.csv
  3. profile size / latency / throughput / RAM, one at a time   -> results/profile.csv
  4. aggregate mean ± std                                       -> results/summary.csv

    python scripts/run_experiments.py               # full run (about an hour on 4 vCPUs)
    python scripts/run_experiments.py --quick       # 1 split, 2 sizes: smoke test
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from iotshield import config as C  # noqa: E402
from iotshield.data import DataLoader  # noqa: E402
from iotshield.evaluation import Evaluator  # noqa: E402
from iotshield.features import FeatureSelector  # noqa: E402
from iotshield.models import MODEL_NAMES, ModelTrainer  # noqa: E402
from iotshield.profiling import Profiler  # noqa: E402

VARIANTS = {"all": None, "no_iat": ["IAT"]}
PIPE_DIR = C.RESULTS_DIR / "_pipelines"   # split-0 pipelines kept for profiling (not committed)


def k_label(k: int | None, variant: str) -> str:
    return "all" if k is None else f"top{k}"


def pipe_path(task: str, variant: str, k: int | None, model: str) -> Path:
    return PIPE_DIR / f"{task}__{variant}__{k_label(k, variant)}__{model}.joblib"


# --------------------------------------------------------------------------- phase 0
def mi_job(task: str, seed: int) -> pd.DataFrame:
    df = DataLoader.load_sample()
    tr, _ = DataLoader.load_splits()[seed]
    X, y, _ = DataLoader.xy(df, task)
    t0 = time.perf_counter()
    s = FeatureSelector.compute_scores(X[tr], y[tr], random_state=seed)
    secs = time.perf_counter() - t0
    return pd.DataFrame({"task": task, "seed": seed, "feature": C.FEATURES, "mi": s,
                         "mi_seconds": secs})


# --------------------------------------------------------------------------- phase 1
def tune_job(task: str, variant: str, k: int | None, scores: np.ndarray) -> tuple:
    df = DataLoader.load_sample()
    tr, _ = DataLoader.load_splits()[0]
    X, y, _ = DataLoader.xy(df, task)
    trainer = ModelTrainer(n_jobs=1)
    rep = trainer.tune(X[tr], y[tr], k, scores, seed=0, exclude=VARIANTS[variant])
    return (task, variant, k_label(k, variant)), trainer.params, rep


# --------------------------------------------------------------------------- phase 2
def grid_job(task: str, variant: str, k: int | None, seed: int, scores: np.ndarray,
             params: dict, models: list[str]) -> dict:
    df = DataLoader.load_sample()
    tr, te = DataLoader.load_splits()[seed]
    X, y, classes = DataLoader.xy(df, task)
    ev = Evaluator(classes)
    trainer = ModelTrainer(n_jobs=1, params=params)
    rows, confusions, rocs, importances = [], {}, {}, []
    for name in models:
        pipe = trainer.build(name, k, scores, seed, exclude=VARIANTS[variant])
        pipe, train_s = trainer.fit(pipe, X[tr], y[tr])
        t0 = time.perf_counter()
        proba = pipe.predict_proba(X[te])
        predict_s = time.perf_counter() - t0
        m = ev.evaluate(y[te], proba.argmax(axis=1), proba)
        cm = m.pop("confusion")
        sizes = Profiler.sizes(pipe)
        key = f"{task}|{variant}|{k_label(k, variant)}|{name}"
        rows.append({"task": task, "variant": variant, "features": k_label(k, variant),
                     "n_features": len(pipe.named_steps["select"].selected_),
                     "model": name, "seed": seed, **m, "train_s": train_s,
                     "batch_predict_s": predict_s, **sizes})
        confusions[key] = cm
        if seed == 0:
            rocs[key] = ev.roc_curves(y[te], proba, max_points=120)
            PIPE_DIR.mkdir(parents=True, exist_ok=True)
            joblib.dump(pipe, pipe_path(task, variant, k, name), compress=3)
        if name in ("RandomForest", "DecisionTree") and k is None:
            sel = pipe.named_steps["select"]
            importances.append(pd.DataFrame({
                "task": task, "variant": variant, "model": name, "seed": seed,
                "feature": sel.selected_names_,
                "importance": pipe.named_steps["model"].feature_importances_}))
    return {"rows": rows, "confusions": confusions, "rocs": rocs,
            "importances": importances}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-profile", action="store_true")
    args = ap.parse_args()

    seeds = [0] if args.quick else C.SEEDS
    sizes = [None, 10] if args.quick else C.FEATURE_SET_SIZES
    tasks = ["binary", "multiclass"]
    variants = list(VARIANTS)
    models = MODEL_NAMES
    out = C.RESULTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    par = Parallel(n_jobs=args.jobs, verbose=5)
    t_start = time.time()

    # ---- phase 0
    print("[0] mutual information", flush=True)
    mi = pd.concat(par(delayed(mi_job)(t, s) for t, s in product(tasks, seeds)))
    mi.to_csv(out / "mi_scores.csv", index=False)
    scores = {(t, s): g.set_index("feature").loc[C.FEATURES, "mi"].to_numpy()
              for (t, s), g in mi.groupby(["task", "seed"])}

    # ---- phase 1
    print("[1] tuning", flush=True)
    tuned = par(delayed(tune_job)(t, v, k, scores[(t, 0)])
                for t, v, k in product(tasks, variants, sizes))
    params = {key: p for key, p, _ in tuned}
    (out / "tuning.json").write_text(json.dumps(
        {"|".join(key): rep for key, _, rep in tuned}, indent=1, default=float))

    # ---- phase 2
    print("[2] train + evaluate", flush=True)
    jobs = list(product(tasks, variants, sizes, seeds))
    res = par(delayed(grid_job)(t, v, k, s, scores[(t, s)], params[(t, v, k_label(k, v))], models)
              for t, v, k, s in jobs)
    runs = pd.DataFrame([r for x in res for r in x["rows"]])
    runs.to_csv(out / "runs.csv", index=False)
    conf: dict[str, np.ndarray] = {}
    for x in res:
        for key, cm in x["confusions"].items():
            conf[key] = conf.get(key, 0) + cm
    (out / "confusion.json").write_text(json.dumps({k: v.tolist() for k, v in conf.items()}))
    rocs = {k: v for x in res for k, v in x["rocs"].items()}
    (out / "roc_seed0.json").write_text(json.dumps(rocs, separators=(",", ":"),
                                                   default=lambda a: round(a, 5)))
    imps = [d for x in res for d in x["importances"]]
    if imps:
        pd.concat(imps).to_csv(out / "importance.csv", index=False)

    # ---- phase 3
    prof_rows = []
    if not args.skip_profile:
        print("[3] profiling (sequential)", flush=True)
        df = DataLoader.load_sample()
        _, te = DataLoader.load_splits()[0]
        Xte = df[C.FEATURES].to_numpy(dtype=float)[te]
        prof = Profiler()
        for t, v, k, name in product(tasks, variants, sizes, models):
            pipe = joblib.load(pipe_path(t, v, k, name))
            p = prof.profile(pipe, Xte)
            prof_rows.append({"task": t, "variant": v, "features": k_label(k, v),
                              "model": name, **p})
            print(f"   {t:10s} {v:6s} {k_label(k, v):5s} {name:20s} "
                  f"{p['size_kb']:9.1f} KB  {p['latency_ms_median']:7.3f} ms", flush=True)
        pd.DataFrame(prof_rows).to_csv(out / "profile.csv", index=False)
        (out / "machine.json").write_text(json.dumps(Profiler.machine(), indent=1))

    # ---- phase 4
    keys = ["task", "variant", "features", "model"]
    summ = Evaluator.aggregate(runs.drop(columns=["seed"]), keys)
    if prof_rows:
        summ = summ.merge(pd.DataFrame(prof_rows).drop(columns=["size_kb", "size_raw_kb"]),
                          on=keys, how="left")
    summ.to_csv(out / "summary.csv", index=False)
    print(f"done in {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
