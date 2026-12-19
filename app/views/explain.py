"""Explainability: global importance, per-prediction contributions and the decision path."""

import altair as alt
import pandas as pd
import streamlit as st

import common

det = common.detector()
common.ensure_record()

common.page_header("Explainability", f"Why **{common.model_label(det)}** decided what it did.",
                   "trend")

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

top_feats = ex["contributions"].head(10)
ups = top_feats[top_feats["contribution"] > 0.01]["feature"].head(3).tolist()
downs = top_feats[top_feats["contribution"] < -0.01]["feature"].head(2).tolist()
if ups:
    txt = (f"**In plain English:** the model predicts **{ex['predicted_class']}** mainly because of "
           f"{', '.join(f'**{f}**' for f in ups)}"
           + (f"; {', '.join(f'**{f}**' for f in downs)} pulled the other way" if downs else "")
           + f". The contributions add up to the model's probability of {ex['probability']:.2f}.")
    common.notice(txt, tone="navy", ico="trend")

left, right = st.columns(2, gap="medium")
with left, common.card("contrib"):
    common.card_title("Top contributing features", "What pushed this verdict up or down", "bars")
    top = ex["contributions"].head(10).copy()
    top["direction"] = top["contribution"].map(lambda v: f"raises P({ex['predicted_class']})"
                                               if v >= 0 else f"lowers P({ex['predicted_class']})")
    top["value_txt"] = top["value"].map(lambda v: f"{v:.6g}")
    chart = alt.Chart(top).mark_bar(height=20, cornerRadiusEnd=5).encode(
        y=alt.Y("feature:N", sort=None, title=None, axis=alt.Axis(labelOverlap=False)),
        x=alt.X("contribution:Q", title=f"Contribution to P({ex['predicted_class']})"),
        color=alt.Color("direction:N", scale=alt.Scale(
            domain=[f"raises P({ex['predicted_class']})", f"lowers P({ex['predicted_class']})"],
            range=[common.POSITIVE, common.NEGATIVE]), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["feature", alt.Tooltip("value_txt:N", title="value"),
                 alt.Tooltip("contribution:Q", format="+.4f")])
    st.altair_chart(common.style(chart.properties(height=36 * len(top) + 120)), width="stretch")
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

with right, common.card("path"):
    common.card_title("Decision path", "The rules one tree applied to this flow", "layers")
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
        html_steps = "".join(
            f"<div class='step'><div class='n'>{int(s.depth)}</div><div>"
            f"<div class='r'>{common.html.escape(str(s.rule))}</div>"
            f"<div class='d'>flow value {s.value:.6g} · {int(s.samples):,} training flows reach "
            f"this node ({common.html.escape(str(s.majority))} {100 * s.majority_share:.0f} %)</div>"
            "</div></div>" for _, s in steps.iterrows())
        html_steps += (f"<div class='step leaf'><div class='n'>✓</div><div><div class='r'>Leaf</div>"
                       f"<div class='d'>{int(leaf.samples):,} training flows, "
                       f"{100 * leaf.majority_share:.1f} % <b>{common.html.escape(str(leaf.majority))}"
                       "</b></div></div></div>")
        common.render(html_steps)

imp = det.global_importance().head(15)
imp_card = common.card("global")
imp_card.__enter__()
common.card_title("Global feature importance", "Which features matter most across all flows", "layers")
bars = alt.Chart(imp).mark_bar(color=common.SERIES, height=18, cornerRadiusEnd=5).encode(
    y=alt.Y("feature:N", sort=None, title=None, axis=alt.Axis(labelOverlap=False)),
    x=alt.X("importance:Q", title=imp["kind"].iloc[0].capitalize()),
    tooltip=["feature", alt.Tooltip("importance:Q", format=".4f")])
st.altair_chart(common.style(bars.properties(height=max(240, 30 * len(imp) + 70))), width="stretch")
imp_card.__exit__(None, None, None)
if "IAT" in imp["feature"].tolist()[:3]:
    common.notice(
        "**IAT ranks near the top, and that is a warning sign.** In this dataset the IAT value of a flow "
        "works almost like a capture identifier: rounding it to a coarse grid already identifies the "
        "34-way label of 78 % of flows (17 % by chance). Part of this model's accuracy may therefore not "
        "carry over to other networks. Compare with the *no IAT* model in the sidebar and see the "
        "*Data audit* page.", tone="amber", ico="gauge")
