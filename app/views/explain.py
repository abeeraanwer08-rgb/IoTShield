"""Explainability: global importance, per-prediction contributions and the decision path."""

import altair as alt
import pandas as pd
import streamlit as st

import common

det = common.detector()
common.ensure_record()

st.title("Explainability")
st.caption(f"Why **{common.model_label(det)}** decided what it did.")

b1, b2, b3, _ = st.columns([1, 1, 1, 2])
if b1.button("Normal sample", icon=":material/check_circle:", width="stretch"):
    common.set_record(common.pick_row("benign"), "held-out benign flow")
if b2.button("Malicious sample", icon=":material/bug_report:", width="stretch"):
    common.set_record(common.pick_row("malicious"), "held-out attack flow")
if b3.button("Random flow", icon=":material/shuffle:", width="stretch"):
    common.set_record(common.pick_row("any"), "random held-out flow")

record = st.session_state["record"]
truth = st.session_state.get("record_truth")
n_trees = len(getattr(det.model, "estimators_", []))
ex = det.explain(record)
pred = det.predict_one(record)
st.caption(f"Explaining: {st.session_state.get('record_source')} (shared with the Single prediction page)"
           + (f" · true class **{truth}**" if truth else ""))
common.verdict_block(pred.verdict, pred.attack_class, pred.threat_score)

left, right = st.columns(2, gap="large")
with left:
    st.subheader("Top contributing features")
    top = ex["contributions"].head(10).copy()
    top["direction"] = top["contribution"].map(lambda v: f"raises P({ex['predicted_class']})"
                                               if v >= 0 else f"lowers P({ex['predicted_class']})")
    top["value_txt"] = top["value"].map(lambda v: f"{v:.6g}")
    chart = alt.Chart(top).mark_bar(height=16, cornerRadiusEnd=4).encode(
        y=alt.Y("feature:N", sort=None, title=None, axis=alt.Axis(labelOverlap=False)),
        x=alt.X("contribution:Q", title=f"Contribution to P({ex['predicted_class']})"),
        color=alt.Color("direction:N", scale=alt.Scale(
            domain=[f"raises P({ex['predicted_class']})", f"lowers P({ex['predicted_class']})"],
            range=[common.POSITIVE, common.NEGATIVE]), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["feature", alt.Tooltip("value_txt:N", title="value"),
                 alt.Tooltip("contribution:Q", format="+.4f")])
    st.altair_chart(common.style(chart.properties(height=26 * len(top) + 20)), width="stretch")
    if ex["bias"] is not None:
        st.caption(f"Method: {ex['method']}. Start from the training prior "
                   f"P({ex['predicted_class']}) = {ex['bias']:.3f}; adding every feature's "
                   f"contribution gives the model's {ex['probability']:.3f} exactly.")
    else:
        st.caption(f"Method: {ex['method']}. Each bar is how much the predicted class's "
                   "probability drops when that feature is set to its training median.")
    st.dataframe(ex["contributions"].head(10)[["feature", "value", "contribution"]],
                 hide_index=True, width="stretch",
                 column_config={"value": st.column_config.NumberColumn(format="%.6g"),
                                "contribution": st.column_config.NumberColumn(format="%+.4f")})

with right:
    st.subheader("Decision path")
    if ex["path"] is None and not det.is_tree_model:
        st.info("This model is not a tree, so it has no decision path. Pick a decision tree or "
                "forest in the sidebar to see the rules.")
    else:
        if n_trees:
            tree_index = st.slider("Tree of the forest", 0, n_trees - 1, 0)
            ex_path = det.explain(record, tree_index=tree_index)["path"]
            st.caption(f"The forest averages {n_trees} trees; this is the path through tree "
                       f"{tree_index}.")
        else:
            ex_path = ex["path"]
        path = pd.DataFrame(ex_path)
        steps = path[path["rule"] != "leaf"]
        leaf = path.iloc[-1]
        for _, s in steps.iterrows():
            st.markdown(f"`{int(s.depth):>2}` **{s.rule}**  \n"
                        f"<span style='color:#666'>flow value {s.value:.6g} · "
                        f"{int(s.samples):,} training flows reach this node "
                        f"({s.majority} {100 * s.majority_share:.0f} %)</span>",
                        unsafe_allow_html=True)
        st.markdown(f"**Leaf:** {int(leaf.samples):,} training flows, "
                    f"{100 * leaf.majority_share:.1f} % **{leaf.majority}**")

st.subheader("Global feature importance")
imp = det.global_importance().head(15)
bars = alt.Chart(imp).mark_bar(color=common.SERIES, height=14, cornerRadiusEnd=4).encode(
    y=alt.Y("feature:N", sort=None, title=None, axis=alt.Axis(labelOverlap=False)),
    x=alt.X("importance:Q", title=imp["kind"].iloc[0].capitalize()),
    tooltip=["feature", alt.Tooltip("importance:Q", format=".4f")])
st.altair_chart(common.style(bars.properties(height=max(160, 22 * len(imp)))), width="stretch")
if "IAT" in imp["feature"].tolist()[:3]:
    st.warning("IAT ranks near the top. In this dataset it takes only three near-constant "
               "values that line up with the traffic groups, which looks like a capture or "
               "extraction artefact rather than behaviour (cause not verified), so part of this "
               "model's accuracy may not carry over to other networks. Compare with the "
               "'no IAT' model in the sidebar.",
               icon=":material/warning:")
