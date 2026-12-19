"""Single prediction: load a normal or malicious held-out flow, edit it, score it."""

import altair as alt
import pandas as pd
import streamlit as st

import common
from common import C

det = common.detector()
log = common.get_logger()
common.ensure_record()

st.title("Single prediction")
st.caption("Score one flow record. Samples come from held-out traffic the model never saw.")

b1, b2, b3, _ = st.columns([1, 1, 1, 2])
if b1.button("Normal sample", icon=":material/check_circle:", width="stretch"):
    common.set_record(common.pick_row("benign"), "held-out benign flow")
    st.session_state["autorun"] = True
if b2.button("Malicious sample", icon=":material/bug_report:", width="stretch"):
    common.set_record(common.pick_row("malicious"), "held-out attack flow")
    st.session_state["autorun"] = True
if b3.button("Random flow", icon=":material/shuffle:", width="stretch"):
    common.set_record(common.pick_row("any"), "random held-out flow")
    st.session_state["autorun"] = True

left, right = st.columns([2, 3], gap="large")

with left:
    st.subheader("Flow record")
    truth = st.session_state.get("record_truth")
    st.caption(f"Source: {st.session_state.get('record_source')}"
               + (f" · true class **{truth}** ({st.session_state.get('record_label')})"
                  if truth else ""))
    show_all = st.toggle("Show all 46 features", value=False,
                         help=f"The model reads {len(det.selected)} features; the others are ignored.")
    rec = st.session_state["record"]
    feats = C.FEATURES if show_all else det.selected
    table = pd.DataFrame({"feature": feats, "value": [rec[f] for f in feats],
                          "used": [f in det.selected for f in feats]})
    edited = st.data_editor(
        table, hide_index=True, width="stretch", height=min(38 * len(feats) + 40, 560),
        disabled=["feature", "used"], key=f"editor_{show_all}_{id(rec)}",
        column_config={"value": st.column_config.NumberColumn("value", format="%.6g"),
                       "used": st.column_config.CheckboxColumn("used by model")})
    predict = st.button("Predict", type="primary", icon=":material/play_arrow:")

if predict or st.session_state.pop("autorun", False):
    record = dict(rec)
    record.update(dict(zip(edited["feature"], edited["value"])))
    st.session_state["record"] = record
    pred = det.predict_one(record)
    log.log(source="single", model=det.name, verdict=pred.verdict,
            attack_class=pred.attack_class, threat_score=pred.threat_score,
            confidence=pred.confidence, latency_ms=pred.latency_ms, true_label=truth,
            features={f: record[f] for f in det.selected})
    st.session_state["last_pred"] = pred

pred = st.session_state.get("last_pred")
with right:
    st.subheader("Verdict")
    if pred is None:
        st.info("Load a sample or press **Predict**.")
    else:
        common.verdict_block(pred.verdict, pred.attack_class, pred.threat_score)
        m1, m2 = st.columns(2)
        m3, m4 = st.columns(2)
        m1.metric("Attack class", pred.attack_class, border=True)
        m2.metric("Threat score", f"{pred.threat_score:.3f}", border=True,
                  help="Probability that the flow is malicious (1 − P(Benign)).")
        m3.metric("Confidence", f"{pred.confidence:.3f}", border=True,
                  help="Probability of the predicted class.")
        m4.metric("Latency", f"{pred.latency_ms:.3f} ms", border=True,
                  help="Wall time of this single predict_proba call (selector + "
                       "preprocessing + model), measured inside the app server.")
        if truth:
            ok = truth == pred.attack_class
            st.caption(("✅ matches" if ok else "❌ differs from") + f" the true class **{truth}**.")
        probs = pd.DataFrame({"class": list(pred.probabilities),
                              "probability": list(pred.probabilities.values())})
        probs["predicted"] = probs["class"] == pred.attack_class
        base = alt.Chart(probs).encode(
            y=alt.Y("class:N", sort=C.CLASSES_8, title=None),
            x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1]), title="Class probability"),
            tooltip=["class", alt.Tooltip("probability:Q", format=".3f")])
        bars = base.mark_bar(cornerRadiusEnd=4, height=16).encode(
            color=alt.condition("datum.predicted", alt.value(common.SERIES), alt.value("#b6d5f8")))
        text = base.mark_text(align="left", dx=4, color="#191919").encode(
            text=alt.Text("probability:Q", format=".2f"))
        st.altair_chart(common.style((bars + text).properties(height=260)), width="stretch")
        st.caption("Logged to the prediction history. See **Explainability** for why.")
