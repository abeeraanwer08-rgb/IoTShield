"""Technical audit of the IoTShield experiments (read-only: nothing in models/ or the
benchmark results is changed).

Writes results/audit.json and results/audit_*.csv, which docs/AUDIT.md quotes.

Sections
  1  split integrity and duplicates (indices, exact rows, near-identical rows)
  2  fitted-on-training-only checks (mutual information, preprocessor)
  3  reproducibility: retrain split-0 configurations and compare with results/runs.csv;
     recompute summary.csv from runs.csv; check confusion matrices against accuracy
  4  scope of the hyper-parameter tuning (it used split 0's training rows)
  5  IAT: structure, single-feature models, coarsening ablation, counterfactual test on
     the shipped model, IAT-bucket-blocked cross-validation
  6  provenance of the shipped models

    python scripts/audit.py            # about 8 minutes on 4 cores
    python scripts/audit.py --fast     # skips the slow sections (3 partly, 5 partly)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from iotshield import config as C  # noqa: E402
from iotshield.data import DataLoader  # noqa: E402
from iotshield.detector import Detector  # noqa: E402
from iotshield.evaluation import Evaluator  # noqa: E402
from iotshield.features import FeatureSelector  # noqa: E402
from iotshield.models import MODEL_NAMES, ModelTrainer  # noqa: E402
from iotshield.preprocessing import Preprocessor  # noqa: E402

F, G, L = C.FEATURES, C.GROUP_COL, C.LABEL_COL
FLOODS = ["DDoS", "DoS", "Mirai"]
OUT: dict = {}


def log(msg: str) -> None:
    print(msg, flush=True)


def tuned_params(task: str, variant: str, feats: str) -> dict:
    t = json.loads((C.RESULTS_DIR / "tuning.json").read_text())[f"{task}|{variant}|{feats}"]
    p = t["RandomForest-small"]
    return {"DecisionTree-pruned": {"ccp_alpha": t["DecisionTree-pruned"]["ccp_alpha"],
                                    "min_samples_leaf": 5},
            "RandomForest-small": {"n_estimators": p["n_estimators"],
                                   "max_leaf_nodes": p["max_leaf_nodes"],
                                   "max_features": None, "min_samples_leaf": 5}}


# --------------------------------------------------------------------------- 1
def section_splits(df: pd.DataFrame, splits: dict) -> None:
    log("[1] split integrity and duplicates")
    h = pd.util.hash_pandas_object(df[F], index=False).to_numpy()
    h_no_iat = pd.util.hash_pandas_object(df[[f for f in F if f != "IAT"]], index=False).to_numpy()
    h_r3 = pd.util.hash_pandas_object(df[F].round(3), index=False).to_numpy()
    y = df[L].to_numpy()
    rows = []
    for s, (tr, te) in splits.items():
        a = pd.Series(y[tr]).value_counts(normalize=True)
        b = pd.Series(y[te]).value_counts(normalize=True).reindex(a.index).fillna(0)
        rows.append({
            "seed": s, "train": len(tr), "test": len(te),
            "index_overlap": int(len(np.intersect1d(tr, te))),
            "covers_all_rows": bool(len(np.union1d(tr, te)) == len(df)),
            "exact_feature_duplicates_test_in_train": int(np.isin(h[te], h[tr]).sum()),
            "duplicates_ignoring_IAT": int(np.isin(h_no_iat[te], h_no_iat[tr]).sum()),
            "duplicates_rounded_3dp": int(np.isin(h_r3[te], h_r3[tr]).sum()),
            "max_label_share_gap": float((a - b).abs().max())})
    # rows identical on the 45 non-IAT features: how many, and do their labels agree?
    g = pd.DataFrame({"h": h_no_iat, "y": y})
    size = g.groupby("h")["y"].transform("size")
    nlab = g.groupby("h")["y"].transform("nunique")
    OUT["twins_ignoring_IAT"] = {
        "rows_in_groups_of_identical_45_features": int((size > 1).sum()),
        "rows_whose_group_has_more_than_one_label": int((nlab > 1).sum()),
        "share_of_all_rows_label_decided_only_by_IAT": float((nlab > 1).mean())}
    tr, te = splits[0]
    tr_lab = g.iloc[tr].groupby("h")["y"].agg(set)
    twins = [(y[i], tr_lab[h_no_iat[i]]) for i in te if h_no_iat[i] in tr_lab.index]
    OUT["test_rows_with_non_IAT_twin_in_train_split0"] = {
        "rows": len(twins), "twin_set_contains_other_label": int(sum(1 for lab, st in twins if st - {lab})),
        "own_label_not_among_twins": int(sum(1 for lab, st in twins if lab not in st))}
    hold = pd.read_csv(C.HOLDOUT_PATH)
    hh = pd.util.hash_pandas_object(hold[F], index=False).to_numpy()
    OUT["holdout_demo"] = {"rows": len(hold), "in_split0_train": int(np.isin(hh, h[tr]).sum()),
                           "in_split0_test": int(np.isin(hh, h[te]).sum())}
    OUT["sample_rows"] = len(df)
    OUT["sample_duplicate_rows"] = int(df.duplicated(subset=F).sum())
    # nearest neighbour of test rows in train (standardised log space, no IAT): how close?
    from sklearn.neighbors import NearestNeighbors
    from iotshield.preprocessing import signed_log1p
    cols = [i for i, f in enumerate(F) if f != "IAT"]
    Z = signed_log1p(df[F].to_numpy(float)[:, cols])
    mu, sd = Z[tr].mean(0), Z[tr].std(0) + 1e-9
    Z = (Z - mu) / sd
    rng = np.random.default_rng(0)
    q = rng.choice(te, 3000, replace=False)
    nn = NearestNeighbors(n_neighbors=2, n_jobs=-1).fit(Z[tr])
    d_tt = nn.kneighbors(Z[q], 1)[0][:, 0]
    nn2 = NearestNeighbors(n_neighbors=2, n_jobs=-1).fit(Z[tr])
    qi = rng.choice(tr, 3000, replace=False)
    d_tr = nn2.kneighbors(Z[qi], 2)[0][:, 1]       # second neighbour = nearest other train row
    OUT["nearest_neighbour_distance_no_IAT"] = {
        "test_to_train_median": float(np.median(d_tt)), "test_to_train_p10": float(np.quantile(d_tt, .1)),
        "train_to_train_median": float(np.median(d_tr)), "train_to_train_p10": float(np.quantile(d_tr, .1)),
        "share_test_within_0.05": float((d_tt < 0.05).mean())}


# --------------------------------------------------------------------------- 2
def section_fit_on_train(df: pd.DataFrame, splits: dict) -> None:
    log("[2] fitted on training data only")
    X, y, _ = DataLoader.xy(df, "multiclass")
    mi = pd.read_csv(C.RESULTS_DIR / "mi_scores.csv")
    res = []
    for seed in (0, 1):
        tr, te = splits[seed]
        stored = mi[(mi.task == "multiclass") & (mi.seed == seed)].set_index("feature").loc[F, "mi"].to_numpy()
        on_train = FeatureSelector.compute_scores(X[tr], y[tr], random_state=seed)
        on_all = FeatureSelector.compute_scores(X, y, random_state=seed)
        res.append({"seed": seed,
                    "stored_vs_recomputed_on_train_max_abs_diff": float(np.abs(stored - on_train).max()),
                    "stored_vs_computed_on_all_rows_max_abs_diff": float(np.abs(stored - on_all).max()),
                    "top10_stored": [F[i] for i in np.argsort(-stored)[:10]],
                    "top10_on_all_rows": [F[i] for i in np.argsort(-on_all)[:10]]})
    OUT["mutual_information"] = res
    # preprocessor statistics equal those of the training rows (not of all rows)
    tr, te = splits[0]
    out = {}
    for method in ("none", "log", "quantile"):
        p = Preprocessor(method=method).fit(X[tr])
        ref = Preprocessor(method=method).fit(X)
        out[method] = {"medians_equal_train": bool(np.allclose(p.medians_, np.nanmedian(X[tr], axis=0))),
                       "medians_differ_from_all_rows": bool(not np.allclose(p.medians_, ref.medians_))}
    # perturbing the test rows cannot change a pipeline fitted on train: refit with test rows altered
    X2 = X.copy()
    X2[te] = X2[te] * 1000 + 7
    T = ModelTrainer(n_jobs=-1, params=tuned_params("multiclass", "all", "all"))
    a = T.build("RandomForest-small", None, None, 0)
    a, _ = T.fit(a, X[tr], y[tr])
    b = T.build("RandomForest-small", None, None, 0)
    b, _ = T.fit(b, X2[tr], y[tr])
    out["fit_independent_of_test_rows"] = bool(np.array_equal(a.predict(X[tr][:2000]), b.predict(X2[tr][:2000])))
    OUT["preprocessor"] = out
    # static: where do the fit calls get their data?
    src = (Path(__file__).parent / "run_experiments.py").read_text()
    OUT["run_experiments_fit_calls"] = {
        "MI computed on X[tr]": "compute_scores(X[tr], y[tr]" in src,
        "pipeline fitted on X[tr]": "trainer.fit(pipe, X[tr], y[tr])" in src,
        "evaluation on X[te]": "pipe.predict_proba(X[te])" in src,
        "tuning inner split of split-0 train": "trainer.tune(X[tr], y[tr]" in src}


# --------------------------------------------------------------------------- 3
def section_repro(df: pd.DataFrame, splits: dict, fast: bool) -> None:
    log("[3] reproducibility")
    runs = pd.read_csv(C.RESULTS_DIR / "runs.csv")
    summ = pd.read_csv(C.RESULTS_DIR / "summary.csv")
    # (a) retrain split-0 configurations and compare with the stored run
    cases = [("multiclass", "all", None), ("multiclass", "no_iat", None), ("binary", "all", None)]
    if not fast:
        cases += [("multiclass", "all", 10), ("binary", "no_iat", 15)]
    tr, te = splits[0]
    rows = []
    for task, variant, k in cases:
        X, y, classes = DataLoader.xy(df, task)
        feats = "all" if k is None else f"top{k}"
        ex = ["IAT"] if variant == "no_iat" else None
        scores = FeatureSelector.compute_scores(X[tr], y[tr], random_state=0)
        T = ModelTrainer(n_jobs=-1, params=tuned_params(task, variant, feats))
        ev = Evaluator(classes)
        for name in MODEL_NAMES:
            if fast and name == "RandomForest":
                continue
            pipe = T.build(name, k, scores, 0, exclude=ex)
            pipe, _ = T.fit(pipe, X[tr], y[tr])
            proba = pipe.predict_proba(X[te])
            m = ev.evaluate(y[te], proba.argmax(1), proba)
            ref = runs[(runs.task == task) & (runs.variant == variant) & (runs.features == feats)
                       & (runs.model == name) & (runs.seed == 0)].iloc[0]
            rows.append({"task": task, "variant": variant, "features": feats, "model": name,
                         **{f"{k_}_stored": float(ref[k_]) for k_ in ("accuracy", "f1_macro", "fpr")},
                         **{f"{k_}_retrained": float(m[k_]) for k_ in ("accuracy", "f1_macro", "fpr")},
                         "max_abs_diff": max(abs(float(ref[k_]) - float(m[k_]))
                                             for k_ in ("accuracy", "f1_macro", "fpr"))})
            log(f"    {task:10s} {variant:6s} {feats:5s} {name:20s} diff {rows[-1]['max_abs_diff']:.2e}")
    r = pd.DataFrame(rows)
    r.to_csv(C.RESULTS_DIR / "audit_reproduction.csv", index=False)
    OUT["reproduction"] = {"n_configs": len(r), "max_abs_diff": float(r.max_abs_diff.max()),
                           "n_exact": int((r.max_abs_diff < 1e-12).sum())}
    # (b) summary.csv recomputed from runs.csv
    keys = ["task", "variant", "features", "model"]
    re = Evaluator.aggregate(runs.drop(columns=["seed"]), keys)
    m = summ.merge(re, on=keys, suffixes=("", "_re"))
    cols = [c for c in re.columns if c.endswith("_mean") or c.endswith("_std")]
    OUT["summary_recomputed_from_runs"] = {
        "rows": len(m), "max_abs_diff": float(max(np.nanmax(np.abs(m[c] - m[c + "_re"])) for c in cols))}
    # (c) confusion matrices agree with the reported accuracy
    conf = json.loads((C.RESULTS_DIR / "confusion.json").read_text())
    diffs = []
    for key, cm in conf.items():
        t, v, f_, mdl = key.split("|")
        cm = np.array(cm, float)
        acc_cm = np.trace(cm) / cm.sum()
        row = summ[(summ.task == t) & (summ.variant == v) & (summ.features == f_) & (summ.model == mdl)].iloc[0]
        diffs.append(abs(acc_cm - row["accuracy_mean"]))
    OUT["confusion_vs_accuracy"] = {"matrices": len(diffs), "max_abs_diff": float(max(diffs))}
    # (d) one metric hand-computed straight from a confusion matrix
    cm = np.array(conf["multiclass|all|all|RandomForest-small"], float)
    prec = np.diag(cm) / cm.sum(0)
    rec = np.diag(cm) / cm.sum(1)
    f1 = 2 * prec * rec / (prec + rec)
    row = summ[(summ.task == "multiclass") & (summ.variant == "all") & (summ.features == "all")
               & (summ.model == "RandomForest-small")].iloc[0]
    OUT["hand_check_RF_small"] = {"macroF1_from_pooled_confusion": float(f1.mean()),
                                  "macroF1_mean_of_5_splits_reported": float(row["f1_macro_mean"])}


# --------------------------------------------------------------------------- 4
def section_tuning(df: pd.DataFrame, splits: dict) -> None:
    log("[4] scope of hyper-parameter tuning")
    runs = pd.read_csv(C.RESULTS_DIR / "runs.csv")
    d = runs[(runs.task == "multiclass") & (runs.variant == "all") & (runs.features == "all")]
    piv = d.pivot(index="seed", columns="model", values="f1_macro")
    piv.to_csv(C.RESULTS_DIR / "audit_f1_by_seed.csv")
    tuned = ["DecisionTree-pruned", "RandomForest-small"]
    untuned = ["DecisionTree", "RandomForest", "MLP"]
    gap = lambda c: float(piv.loc[0, c] - piv.loc[[1, 2, 3, 4], c].mean())    # noqa: E731
    OUT["tuning_scope"] = {
        "split0_minus_mean_of_splits_1to4": {c: gap(c) for c in tuned + untuned},
        "overlap_of_split_k_test_with_split0_train": {
            int(s): float(len(np.intersect1d(splits[s][1], splits[0][0])) / len(splits[s][1]))
            for s in (1, 2, 3, 4)}}
    # model selection used the same test splits that are reported
    summ = pd.read_csv(C.RESULTS_DIR / "summary.csv")
    cand = summ[(summ.task == "multiclass") & (summ.variant == "all")
                & (summ.size_kb_mean <= C.EDGE_MAX_SIZE_KB)
                & (summ.latency_ms_median <= C.EDGE_MAX_LATENCY_MS)] \
        .sort_values("f1_macro_mean", ascending=False)
    OUT["default_selection"] = {
        "candidates_in_budget": len(cand),
        "top3": [{"model": r.model, "features": r.features, "f1": float(r.f1_macro_mean),
                  "std": float(r.f1_macro_std)} for r in cand.head(3).itertuples()]}


# --------------------------------------------------------------------------- 5
def section_iat(df: pd.DataFrame, splits: dict, fast: bool) -> None:
    log("[5] IAT")
    X, y, classes = DataLoader.xy(df, "multiclass")
    tr, te = splits[0]
    ii = F.index("IAT")
    iat = df.IAT
    # (a) structure
    lvl = np.where(iat < 1e7, "~0", np.where(iat < 1.2e8, "~0.83e8", "~1.67e8"))
    ct = pd.crosstab(df[G], lvl, normalize="index").round(4)
    ct.to_csv(C.RESULTS_DIR / "audit_iat_levels_by_class.csv")
    nz = df[iat > 0]
    pur = {}
    for res in (1e6, 1e5, 1e4):
        b = (nz.IAT / res).round().astype(int)
        shuf = nz[L].sample(frac=1, random_state=1).to_numpy()
        pur[f"{res:.0e}"] = {
            "buckets": int(b.nunique()),
            "label34_purity": float(nz.groupby(b)[L].agg(lambda s: s.value_counts().iloc[0]).sum() / len(nz)),
            "label34_purity_shuffled": float(nz.assign(s=shuf).groupby(b)["s"]
                                             .agg(lambda s: s.value_counts().iloc[0]).sum() / len(nz))}
    OUT["iat_structure"] = {
        "distinct_values": int(iat.nunique()), "rows": len(df),
        "share_in_levels": {k: float(v) for k, v in pd.Series(lvl).value_counts(normalize=True).items()},
        "bucket_purity": pur,
        "level_by_class": {c: {k: float(v) for k, v in r.items()} for c, r in ct.iterrows()}}
    # what predicts the IAT level? (Weight does, almost perfectly)
    c3 = np.where(iat < 1e7, 0, np.where(iat < 1.2e8, 1, 2))
    others = [f for f in F if f != "IAT"]
    dt = DecisionTreeClassifier(max_depth=3, random_state=0).fit(df[others], c3)
    OUT["iat_level_predictable_from_others"] = {
        "depth3_tree_accuracy": float(dt.score(df[others], c3)),
        "tree_features": sorted({others[i] for i in dt.tree_.feature if i >= 0})}
    # (b) single-feature models
    dts = DecisionTreeClassifier(max_depth=4, random_state=0).fit(X[tr][:, [ii]], y[tr])
    p = dts.predict(X[te][:, [ii]])
    Xb, yb, _ = DataLoader.xy(df, "binary")
    dtb = DecisionTreeClassifier(max_depth=4, random_state=0).fit(Xb[tr][:, [ii]], yb[tr])
    pb = dtb.predict(Xb[te][:, [ii]])
    OUT["iat_only_tree_depth4"] = {
        "8class_accuracy": float(accuracy_score(y[te], p)), "8class_macroF1": float(f1_score(y[te], p, average="macro")),
        "binary_accuracy": float(accuracy_score(yb[te], pb)),
        "majority_class_accuracy": float(np.bincount(y[te]).max() / len(te))}
    # (c) coarsening ablation on split 0
    Xc = X.copy()
    Xc[:, ii] = c3
    T = ModelTrainer(n_jobs=-1, params=tuned_params("multiclass", "all", "all"))
    variants = {"raw IAT": (X, None), "no IAT": (X, ["IAT"]), "IAT coarsened to 3 levels": (Xc, None),
                "no IAT, Number, Weight": (X, ["IAT", "Number", "Weight"])}
    rows = []
    for vn, (XX, ex) in variants.items():
        for name in (["DecisionTree-pruned", "RandomForest-small"] + ([] if fast else ["RandomForest"])):
            pipe = T.build(name, None, None, 0, exclude=ex)
            pipe, _ = T.fit(pipe, XX[tr], y[tr])
            pr = pipe.predict(XX[te])
            rec = recall_score(y[te], pr, average=None, labels=range(8))
            rows.append({"variant": vn, "model": name, "f1_macro": f1_score(y[te], pr, average="macro"),
                         "accuracy": accuracy_score(y[te], pr), **{classes[i]: rec[i] for i in range(8)}})
            log(f"    ablation {vn:28s} {name:20s} F1 {rows[-1]['f1_macro']:.4f}")
    pd.DataFrame(rows).to_csv(C.RESULTS_DIR / "audit_iat_ablation.csv", index=False)
    # (d) counterfactual on the shipped default model
    reg = json.loads(C.REGISTRY_PATH.read_text())
    det = Detector.load(C.MODELS_DIR / reg["default"])
    test = df.iloc[te].reset_index(drop=True)

    def pred(d: pd.DataFrame) -> pd.DataFrame:
        return det.predict(d.reset_index(drop=True))[0].reset_index(drop=True)

    fl = test[test[G].isin(FLOODS)].reset_index(drop=True)
    be = test[test[G] == C.BENIGN].reset_index(drop=True)
    ot = test[test[G].isin(["Recon", "Spoofing", "Web", "BruteForce"])].reset_index(drop=True)
    cf = {"shipped_model": det.name}
    r0 = pred(fl)
    cf["flood_flows"] = {"n": len(fl), "flagged": float((r0.verdict == "Malicious").mean()),
                         "class_correct": float((r0.attack_class == fl[G]).mean())}
    for v in (0.0, 1.6685e8):
        f2 = fl.assign(IAT=v)
        r = pred(f2)
        cf[f"flood_IAT_set_to_{v:.4g}"] = {"flagged": float((r.verdict == "Malicious").mean()),
                                           "class_correct": float((r.attack_class == f2[G]).mean())}
    cf["benign_flows"] = {"n": len(be), "false_positive_rate": float((pred(be).verdict == "Malicious").mean())}
    cf["benign_IAT_set_to_8.3e7"] = {"flagged": float((pred(be.assign(IAT=8.3e7)).verdict == "Malicious").mean())}
    r1 = pred(ot)
    r2 = pred(ot.assign(IAT=8.3e7))
    cf["nonflood_attacks"] = {"n": len(ot), "class_correct": float((r1.attack_class == ot[G]).mean()),
                              "class_correct_IAT_set_to_8.3e7": float((r2.attack_class == ot[G]).mean())}
    OUT["counterfactual_IAT_on_shipped_model"] = cf
    # (e) IAT-bucket-blocked cross-validation (stress test)
    grp = (iat / 1e4).round().astype(int).to_numpy()
    per_class = pd.DataFrame({"g": grp, "c": df[G]}).groupby("c").g.nunique().to_dict()
    cases, rows = [("blocked by IAT bucket", StratifiedGroupKFold(5, shuffle=True, random_state=0), True),
                   ("random 5-fold (reference)", StratifiedKFold(5, shuffle=True, random_state=0), False)], []
    for cvname, cv, grouped in cases:
        for name in ("DecisionTree-pruned", "RandomForest-small"):
            for vn, ex in (("with IAT", None), ("without IAT", ["IAT"])):
                oof = np.full(len(y), -1)
                it = cv.split(X, y, grp) if grouped else cv.split(X, y)
                for a, b in it:
                    if grouped:
                        assert not set(grp[a]) & set(grp[b])
                    pipe = T.build(name, None, None, 0, exclude=ex)
                    pipe, _ = T.fit(pipe, X[a], y[a])
                    oof[b] = pipe.predict(X[b])
                rec = recall_score(y, oof, average=None, labels=range(8))
                rows.append({"cv": cvname, "model": name, "variant": vn,
                             "f1_macro": f1_score(y, oof, average="macro"),
                             "accuracy": accuracy_score(y, oof), **{classes[i]: rec[i] for i in range(8)}})
                log(f"    {cvname:28s} {name:20s} {vn:11s} F1 {rows[-1]['f1_macro']:.4f}")
    pd.DataFrame(rows).to_csv(C.RESULTS_DIR / "audit_iat_blocked_cv.csv", index=False)
    OUT["iat_blocked_cv_groups"] = {"groups": int(len(np.unique(grp))), "groups_per_class": per_class}


# --------------------------------------------------------------------------- 6
def section_provenance() -> None:
    log("[6] provenance of shipped models")
    reg = json.loads(C.REGISTRY_PATH.read_text())
    out = []
    for m in reg["models"]:
        det = Detector.load(C.MODELS_DIR / m["file"])
        out.append({"file": m["file"], "trained_on": det.bundle.get("trained_on"),
                    "variant": det.bundle.get("variant"), "created": det.bundle.get("created"),
                    "estimator": type(det.model).__name__})
    OUT["shipped_models"] = out
    sd = json.loads((C.RESULTS_DIR / "data_summary.json").read_text())
    OUT["data_summary"] = {k: sd[k] for k in ("source_rows", "candidate_rows", "candidate_duplicates_removed",
                                               "candidate_label_conflicts_removed", "sample_rows",
                                               "source_rows_inf", "source_rows_nan")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--only", nargs="*", type=int, help="run only these sections, e.g. --only 1 2")
    args = ap.parse_args()
    df, splits = DataLoader.load_sample(), DataLoader.load_splits()
    t0 = time.time()
    todo = args.only or [1, 2, 3, 4, 5, 6]
    path = C.RESULTS_DIR / "audit.json"
    if path.exists():
        OUT.update(json.loads(path.read_text()))
    if 1 in todo:
        section_splits(df, splits)
    if 2 in todo:
        section_fit_on_train(df, splits)
    if 3 in todo:
        section_repro(df, splits, args.fast)
    if 4 in todo:
        section_tuning(df, splits)
    if 5 in todo:
        section_iat(df, splits, args.fast)
    if 6 in todo:
        section_provenance()
    path.write_text(json.dumps(OUT, indent=1, default=float))
    log(f"done in {(time.time() - t0) / 60:.1f} min -> {path}")


if __name__ == "__main__":
    main()
