"""Render the report figures (docs/figures/*.png) from results/ and the sample.

    python scripts/make_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from iotshield import config as C  # noqa: E402
from iotshield.data import DataLoader  # noqa: E402

R, OUT = C.RESULTS_DIR, C.FIGURES_DIR
MODEL_COLORS = {
    "DecisionTree-pruned": "#257de0", "RandomForest-small": "#f47230", "MLP": "#00b894",
    "RandomForest": "#f2a600", "DecisionTree": "#ee7fac", "GaussianNB": "#008a17",
}
MODELS = list(MODEL_COLORS)
FS = ["all", "top20", "top15", "top10"]
MARKERS = {"all": "o", "top20": "s", "top15": "^", "top10": "D"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, CRIT = "#257de0", "#f47230", "#dc3c3d"
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#6aabf1", "#1b64be", "#0e3d7e"])
TASK_NAME = {"binary": "Binary (benign vs malicious)", "multiclass": "8-class"}
VAR_NAME = {"all": "all features", "no_iat": "IAT excluded"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200,
    "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print("  wrote", name)


def nfeat(fs: str, variant: str) -> int:
    return (45 if variant == "no_iat" else 46) if fs == "all" else int(fs[3:])


# --------------------------------------------------------------------------- figures
def class_mix(ds: dict) -> None:
    src = pd.Series(ds["source_label_counts"]).groupby(lambda l: DataLoader.to_group(l)).sum()
    smp = pd.Series(ds["sample_group_counts"])
    order = [c for c in C.CLASSES_8][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, s, title, fmt in [
        (axes[0], 100 * src / src.sum(), f"Source mirror ({src.sum() / 1e6:.2f} M rows): share", "{:.2f} %"),
        (axes[1], smp, f"Sample ({smp.sum():,} rows): rows per class", "{:,.0f}")]:
        v = s.reindex(order).fillna(0)
        ax.barh(order, v, color=BLUE, height=0.6)
        for y, x in enumerate(v):
            ax.text(x, y, " " + fmt.format(x), va="center", color=INK, fontsize=9)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, v.max() * 1.25)
    fig.suptitle("Class balance: natural mix vs the capped stratified sample", x=0.01, ha="left",
                 fontweight="bold", color=INK)
    fig.tight_layout()
    save(fig, "class_mix.png")


def iat_strip(df: pd.DataFrame) -> None:
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for i, g in enumerate(C.CLASSES_8[::-1]):
        v = df.loc[df[C.GROUP_COL] == g, "IAT"].to_numpy()
        v = rng.choice(v, size=min(800, len(v)), replace=False) / 1e8
        ax.scatter(v, i + rng.uniform(-0.28, 0.28, len(v)), s=6, color=BLUE, alpha=0.35,
                   linewidths=0)
    ax.set_yticks(range(8), C.CLASSES_8[::-1])
    ax.set_xlabel("IAT value (×10⁸)")
    ax.grid(axis="y", visible=False)
    ax.set_title("IAT collapses into three narrow bands that line up with the traffic groups", loc="left")
    ax.text(0.0, -0.22, "800 random flows per class. DDoS, DoS and Mirai sit almost entirely near 0.83; "
            "benign, web, brute-force and spoofing near 0 or 1.67. Cause not verified.",
            transform=ax.transAxes, color=INK2, fontsize=9)
    save(fig, "iat_bands.png")


def f1_vs_features(summ: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharex=False)
    for r, task in enumerate(["multiclass", "binary"]):
        for c, var in enumerate(["all", "no_iat"]):
            ax = axes[r, c]
            d = summ[(summ.task == task) & (summ.variant == var)]
            for m in MODELS:
                dm = d[d.model == m].set_index("features").reindex(FS)
                x = [nfeat(f, var) for f in FS]
                ax.errorbar(x, 100 * dm.f1_macro_mean, yerr=100 * dm.f1_macro_std, color=MODEL_COLORS[m],
                            marker="o", ms=4, lw=2, capsize=3, label=m)
            ax.set_xticks([10, 15, 20, nfeat("all", var)])
            ax.set_title(f"{TASK_NAME[task]} · {VAR_NAME[var]}", loc="left")
            ax.set_ylabel("Macro-F1 (%)")
            ax.set_xlabel("Number of features (top-k by mutual information)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Feature reduction: macro-F1 (mean ± std, 5 splits) as features are removed",
                 x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "f1_vs_features.png")


def tradeoff(summ: pd.DataFrame, task: str = "multiclass", var: str = "all") -> None:
    d = summ[(summ.task == task) & (summ.variant == var)]
    ok = d[d.model != "GaussianNB"]
    lo, hi = 100 * ok.f1_macro_mean.min(), 100 * ok.f1_macro_mean.max()
    pad = max(0.8, (hi - lo) * 0.12)
    # label offsets (points) for the all-features marker, chosen so neighbours do not collide
    off = {"DecisionTree-pruned": (6, 26, "left"), "RandomForest-small": (8, 12, "left"),
           "MLP": (8, -14, "left"), "RandomForest": (-8, 12, "right"),
           "DecisionTree": (8, -14, "left")}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, col, xlabel, budget, btxt in [
        (axes[0], "size_kb_mean", "Compressed pipeline size (KB, log)", C.EDGE_MAX_SIZE_KB, "100 KB budget"),
        (axes[1], "latency_ms_median", "Median latency per flow (ms, log)", C.EDGE_MAX_LATENCY_MS, "1 ms budget")]:
        ax.axvline(budget, color="#9c9c9c", lw=1)
        ax.text(budget, 0.02, f" {btxt}", transform=ax.get_xaxis_transform(), va="bottom",
                color=INK2, fontsize=9)
        for _, r in ok.iterrows():
            ax.scatter(r[col], 100 * r.f1_macro_mean, s=60, marker=MARKERS[r.features],
                       color=MODEL_COLORS[r.model], edgecolors="white", linewidths=1.5, zorder=3)
        for m, (dx, dy, ha) in off.items():
            r = ok[(ok.model == m) & (ok.features == "all")].iloc[0]
            ax.annotate(m, (r[col], 100 * r.f1_macro_mean), xytext=(dx, dy), ha=ha,
                        textcoords="offset points", fontsize=8.5, color=INK,
                        arrowprops={"arrowstyle": "-", "color": AXIS, "lw": 0.8})
        ax.set_xscale("log")
        ax.set_ylim(lo - pad, hi + 2.2 * pad)
        xs = ok[col]
        ax.set_xlim(xs.min() / 3.5, xs.max() * 3)
        ax.set_xlabel(xlabel)
    nb = d[d.model == "GaussianNB"].f1_macro_mean
    axes[0].text(0.02, 0.98, f"GaussianNB is off scale: macro-F1 {100 * nb.min():.0f}–{100 * nb.max():.0f} %",
                 transform=axes[0].transAxes, va="top", color=INK2, fontsize=9)
    axes[0].set_ylabel("Macro-F1 (%)")
    hm = [plt.Line2D([], [], color=MODEL_COLORS[m], marker="o", ls="", label=m) for m in MODELS[:-1]]
    hf = [plt.Line2D([], [], color=INK2, marker=MARKERS[f], ls="", label=f) for f in FS]
    fig.legend(handles=hm + hf, loc="lower center", ncol=9, fontsize=8.5,
               bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(f"Accuracy against cost · {TASK_NAME[task]}, {VAR_NAME[var]} "
                 "(up and to the left is better)", x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, f"tradeoff_{task}_{var}.png")


def heat(ax, M, xt, yt, fmt="{:.0%}", vmin=0, vmax=1, thresh=0.55):
    ax.imshow(M, cmap=SEQ, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(xt)), xt)
    ax.set_yticks(range(len(yt)), yt)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if v >= 0.005 or fmt != "{:.0%}":
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8.5,
                        color="white" if v > thresh else INK)


def per_class_recall(summ: pd.DataFrame, fs: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True)
    for ax, var in zip(axes, ["all", "no_iat"]):
        d = summ[(summ.task == "multiclass") & (summ.variant == var) & (summ.features == fs)] \
            .set_index("model").reindex(MODELS)
        M = d[[f"recall[{c}]_mean" for c in C.CLASSES_8]].to_numpy()
        heat(ax, M, C.CLASSES_8, MODELS)
        ax.set_title(f"Recall per class · {fs}, {VAR_NAME[var]}", loc="left")
        ax.tick_params(axis="x", labelrotation=0, labelsize=8.5)
    fig.tight_layout()
    save(fig, "per_class_recall.png")


def confusion(conf: dict, model: str, fs: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
    for ax, var in zip(axes, ["all", "no_iat"]):
        cm = np.array(conf[f"multiclass|{var}|{fs}|{model}"], dtype=float)
        heat(ax, cm / cm.sum(axis=1, keepdims=True), C.CLASSES_8, C.CLASSES_8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.tick_params(axis="x", labelrotation=30, labelsize=8.5)
        ax.set_title(f"{model} · {fs}, {VAR_NAME[var]}", loc="left")
    fig.suptitle("Confusion matrices, rows normalised, summed over 5 splits", x=0.01, ha="left",
                 fontweight="bold", color=INK)
    fig.tight_layout()
    save(fig, "confusion_default.png")


def roc_binary(rocs: dict, fs: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, var in zip(axes, ["all", "no_iat"]):
        for m in MODELS:
            c = rocs[f"binary|{var}|{fs}|{m}"]["Malicious"]
            ax.plot(c["fpr"], c["tpr"], color=MODEL_COLORS[m], lw=2,
                    label=f"{m} (AUC {c['auc']:.3f})")
        ax.plot([0, 1], [0, 1], color=AXIS, lw=1)
        ax.set_xlabel("False positive rate (benign flagged)")
        ax.set_ylabel("True positive rate")
        ax.set_title(f"Binary ROC · split 0 · {fs}, {VAR_NAME[var]}", loc="left")
        ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    save(fig, "roc_binary.png")


def roc_multiclass(rocs: dict, model: str, fs: str) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.6), sharex=True, sharey=True)
    for ax, cls in zip(axes.ravel(), C.CLASSES_8):
        for var, color in [("all", BLUE), ("no_iat", ORANGE)]:
            c = rocs[f"multiclass|{var}|{fs}|{model}"][cls]
            ax.plot(c["fpr"], c["tpr"], color=color, lw=2,
                    label=f"{VAR_NAME[var]} · AUC {c['auc']:.3f}")
        ax.plot([0, 1], [0, 1], color=AXIS, lw=1)
        ax.set_title(cls, loc="left")
        ax.legend(loc="lower right", fontsize=7.5)
    for ax in axes[1]:
        ax.set_xlabel("FPR")
    for ax in axes[:, 0]:
        ax.set_ylabel("TPR")
    fig.suptitle(f"One-vs-rest ROC per class · {model}, {fs}, split 0", x=0.01, ha="left",
                 fontweight="bold", color=INK)
    fig.tight_layout()
    save(fig, "roc_multiclass.png")


def importance(mi: pd.DataFrame, imp: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    m = mi[mi.task == "multiclass"].groupby("feature")["mi"].agg(["mean", "std"]) \
        .sort_values("mean", ascending=False).head(20)[::-1]
    axes[0].barh(m.index, m["mean"], xerr=m["std"], color=BLUE, height=0.6,
                 error_kw={"ecolor": INK2, "lw": 1})
    axes[0].set_title("Mutual information with the 8-class label (mean ± std, 5 splits)",
                      loc="left", fontsize=10)
    axes[0].set_xlabel("MI (nats)")
    r = imp[(imp.task == "multiclass") & (imp.variant == "all") & (imp.model == "RandomForest")] \
        .groupby("feature")["importance"].agg(["mean", "std"]) \
        .sort_values("mean", ascending=False).head(20)[::-1]
    axes[1].barh(r.index, r["mean"], xerr=r["std"], color=BLUE, height=0.6,
                 error_kw={"ecolor": INK2, "lw": 1})
    axes[1].set_title("Random forest impurity importance (100 trees, all features)",
                      loc="left", fontsize=10)
    axes[1].set_xlabel("Mean decrease in impurity")
    for ax in axes:
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelsize=8.5)
    fig.tight_layout()
    save(fig, "feature_importance.png")


def iat_ablation(summ: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for ax, task in zip(axes, ["multiclass", "binary"]):
        d = summ[(summ.task == task) & (summ.features == "all")]
        for i, m in enumerate(MODELS[::-1]):
            a = 100 * d[(d.model == m) & (d.variant == "all")].f1_macro_mean.iloc[0]
            b = 100 * d[(d.model == m) & (d.variant == "no_iat")].f1_macro_mean.iloc[0]
            ax.plot([b, a], [i, i], color=AXIS, lw=2, zorder=1)
            ax.scatter([a], [i], color=BLUE, s=50, zorder=2, edgecolors="white", linewidths=1.5,
                       label="with IAT" if i == 0 else None)
            ax.scatter([b], [i], color=ORANGE, s=50, zorder=2, edgecolors="white", linewidths=1.5,
                       label="without IAT" if i == 0 else None)
            ax.text(max(a, b) + 0.8, i, f"−{a - b:.1f} pts", va="center", fontsize=8.5, color=INK2)
        ax.set_yticks(range(len(MODELS)), MODELS[::-1])
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Macro-F1 (%), all other features kept")
        ax.set_title(TASK_NAME[task], loc="left")
        ax.legend(loc="lower left", fontsize=8.5)
    fig.suptitle("What IAT is worth: macro-F1 with and without it (mean of 5 splits)", x=0.01,
                 ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    save(fig, "iat_ablation.png")


def main() -> None:
    summ = pd.read_csv(R / "summary.csv")
    reg = json.loads(C.REGISTRY_PATH.read_text())
    default = next(m for m in reg["models"] if m["file"] == reg["default"])
    model, fs = default["model"], default["feature_set"]
    ds = json.loads((R / "data_summary.json").read_text())
    df = DataLoader.load_sample() if C.SAMPLE_PATH.exists() else None

    class_mix(ds)
    if df is not None:
        iat_strip(df)
    f1_vs_features(summ)
    tradeoff(summ, "multiclass", "all")
    tradeoff(summ, "multiclass", "no_iat")
    per_class_recall(summ, fs)
    confusion(json.loads((R / "confusion.json").read_text()), model, fs)
    rocs = json.loads((R / "roc_seed0.json").read_text())
    roc_binary(rocs, fs)
    roc_multiclass(rocs, model, fs)
    importance(pd.read_csv(R / "mi_scores.csv"), pd.read_csv(R / "importance.csv"))
    iat_ablation(summ)


if __name__ == "__main__":
    main()
