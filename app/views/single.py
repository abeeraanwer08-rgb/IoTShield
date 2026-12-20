"""Single prediction: load a normal or malicious held-out flow, edit it, score it."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import common
import explain_ui
from common import C

det = common.detector()
log = common.get_logger()
common.ensure_record()

common.page_header("Single prediction",
                   "Score one flow record. Samples come from held-out traffic the model never saw.",
                   "target")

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

left, right = st.columns([2, 3], gap="medium")

with left, common.card("record"):
    common.card_title("Flow record", "Edit any value, then press Predict", "file")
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
    st.session_state["last_pred_id"] = log.log(
        source="single", model=det.name, verdict=pred.verdict,
        attack_class=pred.attack_class, threat_score=pred.threat_score,
        confidence=pred.confidence, latency_ms=pred.latency_ms, true_label=truth,
        features={f: record[f] for f in det.selected},
        ref=f"{st.session_state.get('record_source')}"
            + (f" · row {st.session_state['record_row']}" if st.session_state.get("record_row") else ""))
    st.session_state["last_pred"] = pred

pred = st.session_state.get("last_pred")
with right:
    if pred is None:
        with common.card("verdict"):
            common.card_title("Verdict", None, "shield")
            st.info("Load a sample or press **Predict**.")
    else:
        common.verdict_block(pred.verdict, pred.attack_class, pred.threat_score)
        malicious = pred.verdict != C.BENIGN
        sev = common.severity(pred.threat_score)
        common.kpi_cards([
            dict(label="Attack class", value=pred.attack_class, tone="red" if malicious else "green",
                 sub="predicted class"),
            dict(label="Severity", value=sev, tone="green" if sev == "Clear" else ("navy" if sev == "Low" else "red"),
                 sub="band of the threat score",
                 help="Critical >= 0.90, High >= 0.70, Medium >= 0.50, Low >= 0.20, Clear below. "
                      "A confidence band of the model's output, not an impact assessment."),
            dict(label="Threat score", value=f"{pred.threat_score:.3f}", tone="red" if malicious else "green",
                 sub="1 − P(Benign)", help="Probability that the flow is malicious (1 − P(Benign))."),
            dict(label="Confidence", value=f"{pred.confidence:.3f}", sub="P(predicted class)",
                 help="Probability of the predicted class."),
            dict(label="Latency", value=f"{pred.latency_ms:.3f} ms", sub="one predict_proba call",
                 help="Wall time of this single predict_proba call (selector + preprocessing + "
                      "model), measured inside the app server."),
        ])
        if st.button("Explain prediction", icon=":material/lightbulb:", type="primary",
                     help="Why the model made this prediction, for exactly this record"):
            edited_vals = any(abs(st.session_state["record"][f] - st.session_state["record_orig"][f]) > 1e-12
                              for f in C.FEATURES)
            row_no = st.session_state.get("record_row")
            explain_ui.open_explanation(
                {f: st.session_state["record"][f] for f in C.FEATURES},
                record_id=f"IS-{st.session_state.get('last_pred_id', 0):06d}",
                source=f"Single prediction · {st.session_state.get('record_source')}"
                       + (f" · holdout_traffic.csv row {row_no}" if row_no else "")
                       + (" · values edited" if edited_vals else ""),
                actual=None if edited_vals else truth,
                actual_note="n/a (values were edited)" if edited_vals else None)
        with common.card("probs"):
            common.card_title("Class probabilities", "How the model splits its belief across the 8 classes")
            if truth:
                ok = truth == pred.attack_class
                st.caption(("✅ matches" if ok else "❌ differs from") + f" the true class **{truth}**.")
            probs = pd.DataFrame({"class": list(pred.probabilities),
                                  "probability": list(pred.probabilities.values())})
            probs["predicted"] = probs["class"] == pred.attack_class
            # Matplotlib bar chart (course requirement: at least one Matplotlib visualisation in the GUI).
            hot = common.GOOD if not malicious else common.CRITICAL
            fig, ax = plt.subplots(figsize=(6.2, 2.9), dpi=110)
            order = list(C.CLASSES_8)[::-1]
            vals = [float(pred.probabilities[c]) for c in order]
            bars = ax.barh(order, vals, color=[hot if c == pred.attack_class else common.SOFT for c in order], height=0.62)
            for rect, v in zip(bars, vals):
                ax.text(min(v, 1.0) + 0.02, rect.get_y() + rect.get_height() / 2, f"{v:.2f}", va="center",
                        fontsize=9, fontweight="bold", color=common.INK)
            ax.set_xlim(0, 1.12)
            ax.set_xlabel("Class probability", fontsize=9, color=common.INK)
            ax.set_xticks([0, .25, .5, .75, 1])
            ax.tick_params(labelsize=9, colors=common.INK, length=0)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.grid(axis="x", color="#E3E9F5", linewidth=0.8)
            ax.set_axisbelow(True)
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)
            st.caption("Logged to the prediction history. Press **Explain prediction** to see why.")
