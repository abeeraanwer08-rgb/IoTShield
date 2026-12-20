"""'Explain prediction': one panel shared by every page that shows a prediction.

Everything shown is computed from the model for that exact record: the feature
contributions come from ``Detector.explain`` (an exact path decomposition for trees,
occlusion for the MLP and Naive Bayes), and the plain-English sentence is generated
from those numbers, not written by hand.
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

import common
from common import C


def explanation_text(ex: dict) -> str:
    """Plain-English reason built from the model's own contributions for one record."""
    cls, p, c = ex["predicted_class"], ex["probability"], ex["contributions"]
    ups = c[c["contribution"] > 0.005].head(3)
    downs = c[c["contribution"] < -0.005].head(2)
    parts = [f"The model predicts **{cls}** with probability {p:.0%}."]
    if len(ups):
        parts.append("The strongest evidence for it: " + "; ".join(
            f"**{r.feature}** = {r.value:.6g} ({r.contribution:+.2f})" for r in ups.itertuples()) + ".")
    else:
        parts.append("No single feature dominates this decision.")
    if len(downs):
        parts.append("Evidence against it: " + "; ".join(
            f"**{r.feature}** = {r.value:.6g} ({r.contribution:+.2f})" for r in downs.itertuples()) + ".")
    if ex["bias"] is not None:
        parts.append(f"Starting from the training prior of {ex['bias']:.2f} for {cls}, the "
                     f"contributions of all features add up to {p:.2f}.")
    else:
        parts.append(f"Each number is how much the probability of {cls} falls when that feature is "
                     "replaced by its training median.")
    if "IAT" in c.head(3)["feature"].tolist():
        parts.append("**IAT** is one of the top factors. In this dataset IAT can act like a capture "
                     "identifier, so treat this part of the explanation with caution.")
    return " ".join(parts)


def _chart(ex: dict) -> alt.Chart:
    cls = ex["predicted_class"]
    top = ex["contributions"].head(8).copy()
    up, down = f"raises P({cls})", f"lowers P({cls})"
    top["direction"] = top["contribution"].map(lambda v: up if v >= 0 else down)
    top["value_txt"] = top["value"].map(lambda v: f"{v:.6g}")
    chart = alt.Chart(top).mark_bar(height=16, cornerRadiusEnd=3).encode(
        y=alt.Y("feature:N", sort=None, title=None, axis=alt.Axis(labelOverlap=False)),
        x=alt.X("contribution:Q", title=f"Contribution to P({cls})"),
        color=alt.Color("direction:N", scale=alt.Scale(domain=[up, down],
                        range=[common.POSITIVE, common.NEGATIVE]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["feature", alt.Tooltip("value_txt:N", title="value"),
                 alt.Tooltip("contribution:Q", format="+.4f")])
    return common.style(chart.properties(height=26 * len(top) + 90))


def panel(det, record: dict, *, record_id: str, source: str, actual: str | None = None,
          actual_note: str | None = None, full_record: dict | None = None) -> None:
    """The explanation for one record. ``record`` holds the features the model reads;
    ``full_record`` (optional) holds all 46 values for the value table."""
    try:
        pred = det.predict_one(record)
        ex = det.explain(record)
    except Exception as exc:  # noqa: BLE001 - never crash the page on a bad record
        st.error(f"This record cannot be explained: {exc}")
        return

    common.verdict_block(pred.verdict, pred.attack_class, pred.threat_score)
    sev = common.severity(pred.threat_score)
    if actual:
        mark = "match" if actual == pred.attack_class else "differs"
        actual_html = f"{common.html.escape(actual)} <span class='tag-{mark}'>{mark}</span>"
    else:
        actual_html = common.html.escape(actual_note or "not available")
    common.detail_grid([
        ("Record ID", f"<code>{common.html.escape(record_id)}</code>"),
        ("Source", common.html.escape(source)),
        ("Actual class", actual_html),
        ("Predicted class", f"<b>{common.html.escape(pred.attack_class)}</b>"),
        ("Confidence", f"{pred.confidence:.3f}"),
        ("Threat score", f"{pred.threat_score:.3f}"),
        ("Severity", common.sev_badge(sev)),
        ("Model", common.html.escape(det.name)),
    ])

    common.notice(explanation_text(ex), tone="navy")
    if pred.verdict == "Benign" and pred.threat_score >= 0.20:
        common.notice(
            f"Borderline flow. The most likely single class is Benign, but the attack classes "
            f"together get {pred.threat_score:.0%} of the probability. The verdict follows the "
            f"top class, so the app calls it benign; the threat score and severity show it is "
            f"worth a second look.", tone="amber", ico="shield-alert")
    left, right = st.columns([1, 1], gap="small")
    with left:
        common.card_title("Features driving this prediction", "Longest bars mattered most")
        st.altair_chart(_chart(ex), width="stretch")
    with right:
        common.card_title("Actual values of those features")
        st.dataframe(ex["contributions"].head(8)[["feature", "value", "contribution"]],
                     hide_index=True, width="stretch", height=8 * 35 + 38,
                     column_config={"value": st.column_config.NumberColumn("value", format="%.6g"),
                                    "contribution": st.column_config.NumberColumn(
                                        "contribution", format="%+.4f")})
    st.caption(f"Method: {ex['method']}. Computed from the {det.name} model for this record.")

    with st.expander("All feature values of this record"):
        vals = full_record if full_record is not None else record
        names = [f for f in C.FEATURES if f in vals]
        st.dataframe(pd.DataFrame({"feature": names, "value": [vals[f] for f in names],
                                   "used by model": [f in det.selected for f in names]}),
                     hide_index=True, width="stretch", height=300,
                     column_config={"value": st.column_config.NumberColumn(format="%.6g")})

    n_trees = len(getattr(det.model, "estimators_", []))
    if det.is_tree_model:
        with st.expander("Decision path (the rules a tree applied to this record)"):
            tree_index = 0
            if n_trees > 1:
                tree_index = st.slider("Tree of the forest", 0, n_trees - 1, 0, key=f"tree_{record_id}")
                st.caption(f"The forest averages {n_trees} trees; this is the path through tree {tree_index}.")
            path = pd.DataFrame(det.explain(record, tree_index=tree_index)["path"])
            steps, leaf = path[path["rule"] != "leaf"], path.iloc[-1]
            html_steps = "".join(
                f"<div class='step'><div class='n'>{int(s.depth)}</div><div>"
                f"<div class='r'>{common.html.escape(str(s.rule))}</div>"
                f"<div class='d'>this record: {s.value:.6g} · {int(s.samples):,} training flows reach "
                f"this node ({common.html.escape(str(s.majority))} {100 * s.majority_share:.0f} %)</div>"
                "</div></div>" for _, s in steps.iterrows())
            html_steps += (f"<div class='step leaf'><div class='n'>✓</div><div><div class='r'>Leaf</div>"
                           f"<div class='d'>{int(leaf.samples):,} training flows, "
                           f"{100 * leaf.majority_share:.1f} % <b>{common.html.escape(str(leaf.majority))}"
                           "</b></div></div></div>")
            common.render(html_steps)


@st.dialog("Explain prediction", width="large")
def _dialog(model_file: str, record: dict, meta: dict) -> None:
    panel(common.load_detector(model_file), record, **meta)


def open_explanation(record: dict, *, model_file: str | None = None, **meta) -> None:
    """Open the explanation of one record in a dialog."""
    _dialog(model_file or common.current_file(), dict(record), meta)
