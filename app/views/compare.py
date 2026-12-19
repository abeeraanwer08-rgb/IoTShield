"""Model comparison: detection quality against size and speed (5-split benchmark)."""

import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import common
from common import C

summ = common.summary()
machine = json.loads((C.RESULTS_DIR / "machine.json").read_text()) \
    if (C.RESULTS_DIR / "machine.json").exists() else {}

st.title("Model comparison")
st.caption("Mean ± std over 5 seeded stratified splits (same splits for every model). "
           "Size, latency, throughput and RAM were measured single-threaded on the split-0 "
           f"models ({machine.get('processor', 'n/a')}, Python {machine.get('python', '?')}).")

f1, f2, f3 = st.columns([1, 1, 1])
task = f1.segmented_control("Task", ["multiclass", "binary"], default="multiclass",
                            format_func={"multiclass": "8-class", "binary": "Binary"}.get,
                            required=True)
variant = f2.segmented_control("Features", ["all", "no_iat"], default="all", required=True,
                               format_func={"all": "All 46", "no_iat": "Without IAT"}.get,
                               help="IAT takes three near-constant values that line up with the traffic "
                                    "groups, which may be an artefact; 'Without IAT' shows what "
                                    "is left without it.")
metric = f3.segmented_control("Metric", ["f1_macro", "accuracy"], default="f1_macro",
                              required=True,
                              format_func={"f1_macro": "Macro-F1", "accuracy": "Accuracy"}.get)

d = summ[(summ.task == task) & (summ.variant == variant)].copy()
d["Model"] = d["model"]
d["Feature set"] = d["features"]
d["score"] = d[f"{metric}_mean"]
d["score_txt"] = d.apply(lambda r: f"{100 * r[f'{metric}_mean']:.2f} ± {100 * r[f'{metric}_std']:.2f} %", axis=1)
label = {"f1_macro": "Macro-F1", "accuracy": "Accuracy"}[metric]
colors = alt.Scale(domain=common.MODEL_ORDER, range=list(common.MODEL_COLORS.values()))
shapes = alt.Scale(domain=common.FEATURE_SET_ORDER,
                   range=["circle", "square", "triangle-up", "diamond"])


ok = d[d["model"] != "GaussianNB"]
y_lo, y_hi = float(ok["score"].min()), float(ok["score"].max())
y_pad = max(0.008, (y_hi - y_lo) * 0.12)
nb = d[d["model"] == "GaussianNB"]["score"]


def scatter(x: str, title: str, budget: float, budget_label: str) -> alt.Chart:
    lo = float(ok[x].min()) / 2
    hi = float(max(ok[x].max(), budget)) * 1.8
    ydom = [y_lo - y_pad, y_hi + 2.2 * y_pad]
    base = alt.Chart(ok).encode(
        x=alt.X(f"{x}:Q", scale=alt.Scale(type="log", domain=[lo, hi]), title=title),
        y=alt.Y("score:Q", scale=alt.Scale(domain=ydom, clamp=True), title=label,
                axis=alt.Axis(format=".1%")))
    pts = base.mark_point(filled=True, size=110, opacity=0.95, stroke="white", strokeWidth=2).encode(
        color=alt.Color("Model:N", scale=colors, legend=alt.Legend(orient="bottom", columns=3)),
        shape=alt.Shape("Feature set:N", scale=shapes, legend=alt.Legend(orient="bottom")),
        tooltip=["Model", "Feature set", alt.Tooltip("score_txt:N", title=label),
                 alt.Tooltip(f"{x}:Q", title=title, format=",.3f")])
    placement = {"DecisionTree-pruned": (-10, -4, "right"), "RandomForest-small": (10, -10, "left"),
                 "MLP": (10, 10, "left"), "RandomForest": (10, -4, "left"),
                 "DecisionTree": (10, 10, "left")}
    names = alt.layer(*[
        base.transform_filter(f"datum['Feature set'] == 'all' && datum.Model == '{m}'")
        .mark_text(align=ha, dx=dx, dy=dy, fontSize=11, color="#191919").encode(text="Model:N")
        for m, (dx, dy, ha) in placement.items()])
    rule_df = pd.DataFrame({"x": [budget], "t": [budget_label]})
    rule = alt.Chart(rule_df).mark_rule(color="#9c9c9c", strokeWidth=1).encode(x="x:Q")
    rule_t = alt.Chart(rule_df).mark_text(align="left", dx=4, baseline="top", color=common.INK2,
                                          fontSize=11).encode(x="x:Q", y=alt.value(6), text="t:N")
    return (rule + rule_t + pts + names).properties(height=400)


c1, c2 = st.columns(2, gap="large")
with c1:
    st.subheader(f"{label} vs model size")
    st.altair_chart(common.style(scatter("size_kb_mean", "Compressed size (KB, log scale)",
                                         C.EDGE_MAX_SIZE_KB, "100 KB budget")), width="stretch")
with c2:
    st.subheader(f"{label} vs latency")
    st.altair_chart(common.style(scatter("latency_ms_median",
                                         "Median latency per flow (ms, log scale)",
                                         C.EDGE_MAX_LATENCY_MS, "1 ms budget")), width="stretch")
st.caption("Colour = model, shape = feature set; names mark the all-features point. "
           "Up and to the left is better. "
           f"GaussianNB is off the scale ({100 * nb.min():.0f}–{100 * nb.max():.0f} % {label}); "
           "see the table below.")

st.subheader("All configurations")


def pm(col: str, pct: bool = True) -> pd.Series:
    if pct:
        return d.apply(lambda r: f"{100 * r[col + '_mean']:.2f} ± {100 * r[col + '_std']:.2f}", axis=1)
    return d.apply(lambda r: f"{r[col + '_mean']:.4f} ± {r[col + '_std']:.4f}", axis=1)


tbl = pd.DataFrame({
    "Model": d["model"], "Features": d["features"], "#": d["n_features_mean"].astype(int),
    "Accuracy %": pm("accuracy"), "Precision %": pm("precision_macro"),
    "Recall %": pm("recall_macro"), "Macro-F1 %": pm("f1_macro"), "FPR %": pm("fpr"),
    "ROC-AUC": pm("roc_auc", pct=False),
    "Size KB": d["size_kb_mean"].round(1), "Latency ms": d["latency_ms_median"].round(3),
    "p95 ms": d["latency_ms_p95"].round(3),
    "Flows/s (batch)": d["throughput_per_s"].round(0).astype("Int64"),
    "RAM KB": d["ram_model_kb"].round(0).astype("Int64"),
    "Train s": d["train_s_mean"].round(2),
})
tbl["_o"] = tbl["Model"].map({m: i for i, m in enumerate(common.MODEL_ORDER)}) * 10 + \
    tbl["Features"].map({f: i for i, f in enumerate(common.FEATURE_SET_ORDER)})
st.dataframe(tbl.sort_values("_o").drop(columns="_o"), hide_index=True, width="stretch",
             height=420)
st.caption("FPR = share of benign flows flagged as an attack. Size = joblib file of the whole "
           "pipeline (zlib-3). RAM = Python heap held by the loaded model. Train time is "
           "single-threaded.")
st.download_button("Download summary CSV", d.drop(columns=["Model", "Feature set", "score",
                                                           "score_txt"]).to_csv(index=False).encode(),
                   f"iotshield_summary_{task}_{variant}.csv", mime="text/csv",
                   icon=":material/download:")

if task == "multiclass":
    st.subheader("Per-class recall")
    fs = st.segmented_control("Feature set", common.FEATURE_SET_ORDER, default="all",
                              required=True, key="cmp_fs")
    r = d[d.features == fs]
    rec = pd.DataFrame([(row.model, c, row[f"recall[{c}]_mean"], row[f"recall[{c}]_std"])
                        for _, row in r.iterrows() for c in C.CLASSES_8],
                       columns=["Model", "Class", "recall", "std"])
    heat = alt.Chart(rec).encode(
        x=alt.X("Class:N", sort=C.CLASSES_8, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Model:N", sort=common.MODEL_ORDER, title=None))
    cells = heat.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color("recall:Q", scale=alt.Scale(range=["#eaf3fe", "#0e3d7e"], domain=[0.5, 1]),
                        legend=alt.Legend(title="Recall", format=".0%")),
        tooltip=["Model", "Class", alt.Tooltip("recall:Q", format=".2%"),
                 alt.Tooltip("std:Q", format=".2%")])
    txt = heat.mark_text(fontSize=11).encode(
        text=alt.Text("recall:Q", format=".0%"),
        color=alt.condition("datum.recall > 0.8", alt.value("white"), alt.value("#191919")))
    st.altair_chart(common.style((cells + txt).properties(height=260)), width="stretch")

    st.subheader("Confusion matrix (summed over 5 splits)")
    m = st.selectbox("Model", common.MODEL_ORDER, key="cmp_cm_model")
    cm = np.array(common.confusions()[f"{task}|{variant}|{fs}|{m}"], dtype=float)
    norm = cm / cm.sum(axis=1, keepdims=True)
    cmd = pd.DataFrame([(C.CLASSES_8[i], C.CLASSES_8[j], norm[i, j], int(cm[i, j]))
                        for i in range(8) for j in range(8)],
                       columns=["True", "Predicted", "share", "count"])
    base = alt.Chart(cmd).encode(
        x=alt.X("Predicted:N", sort=C.CLASSES_8, axis=alt.Axis(labelAngle=0, orient="top")),
        y=alt.Y("True:N", sort=C.CLASSES_8))
    cells = base.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color("share:Q", scale=alt.Scale(range=["#ffffff", "#0e3d7e"], domain=[0, 1]),
                        legend=alt.Legend(title="Row share", format=".0%")),
        tooltip=["True", "Predicted", "count", alt.Tooltip("share:Q", format=".2%")])
    txt = base.transform_filter("datum.share >= 0.005").mark_text(fontSize=11).encode(
        text=alt.Text("share:Q", format=".0%"),
        color=alt.condition("datum.share > 0.5", alt.value("white"), alt.value("#191919")))
    st.altair_chart(common.style((cells + txt).properties(height=340)), width="stretch")
    st.caption("Rows are true classes and sum to 100 %. Cells below 0.5 % are left blank.")
