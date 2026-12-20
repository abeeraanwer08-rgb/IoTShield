"""Dashboard: model facts, live totals, traffic mix, attack mix and recent alerts."""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import common
from common import C

det = common.detector()
log = common.get_logger()

common.page_header(
    "Security overview",
    f"Flow-level intrusion detection for IoT gateways, running the **{det.name}** model.",
    "gauge")

common.notice(
    "**Read the benchmark numbers with care.** They come from random row splits of one dataset, and the "
    "**IAT** feature behaves almost like a capture identifier (the *Data audit* page shows the evidence). "
    "Without IAT the macro-F1 is about 67 % instead of 88 %, and on unseen captures it may be lower still.",
    tone="amber", ico="gauge")

m = det.bundle.get("metrics", {})
prof = det.bundle.get("profile", {})
rec = m.get("per_class_recall", {})
flood = [rec[c] for c in ("DDoS", "DoS", "Mirai") if c in rec]

# --- what the model is (benchmark facts, read from the model bundle) ---------------------------
common.kpi_cards([
    dict(label="Model size", value=common.fmt_kb(prof.get("size_kb", 0)), icon="box", tone="navy",
         sub="compressed pipeline"),
    dict(label="Latency / flow", value=f"{prof.get('latency_ms_median', 0):.2f} ms", icon="clock",
         tone="navy", sub="median, single thread"),
    dict(label="Flood recall", value=f"{100 * min(flood):.1f} %" if flood else "n/a", icon="shield-check",
         tone="green", sub="lowest of DDoS / DoS / Mirai"),
    dict(label="Macro-F1", value=f"{100 * m.get('f1_macro', {}).get('mean', 0):.1f} %", icon="award",
         tone="navy", sub="8 classes, mean of 5 splits"),
])

# --- live activity ------------------------------------------------------------------------------
stats = log.stats()
if stats["total"] == 0:
    with common.card("empty"):
        common.card_title("No predictions logged yet", "Score some flows on the other pages, "
                          "or fill the history with held-out traffic now.", "database")
        if st.button("Score 500 held-out flows", icon=":material/bolt:", type="primary"):
            hold = common.holdout().sample(500, random_state=int(np.random.default_rng().integers(1e6)))
            X, _ = det.validate(hold)
            res, total_ms = det.predict_matrix(X)
            log.log_many(res, source="dashboard-seed", model=det.name,
                         latency_ms=total_ms / len(res), true_labels=hold[C.GROUP_COL])
            st.rerun()

benign = stats["class_mix"].get(C.BENIGN, 0)
lat = stats["avg_latency_ms"]
common.kpi_cards([
    dict(label="Flows scored", value=f"{stats['total']:,}", icon="activity", tone="navy",
         sub="all sources, all time"),
    dict(label="Benign", value=f"{benign:,}", icon="shield-check", tone="green", sub="verdict: benign"),
    dict(label="Threats flagged", value=f"{stats['threats']:,}", icon="shield-alert", tone="red",
         sub="verdict: malicious"),
    dict(label="Threat share", value=f"{stats['threat_pct']:.1f} %", icon="percent", tone="navy",
         sub="of scored flows"),
    dict(label="Mean latency", value="n/a" if lat is None else f"{lat:.3f} ms", icon="zap", tone="navy",
         sub="per flow, as logged",
         help="Single predictions are timed one by one; bulk and replay batches report "
              "batch time divided by rows."),
])


def recall_chart() -> None:
    cap = pd.DataFrame({"class": list(rec), "recall": list(rec.values())})
    cap["kind"] = np.where(cap["class"] == C.BENIGN, "Benign", "Attack")
    base = alt.Chart(cap).encode(
        y=alt.Y("class:N", sort=C.CLASSES_8, title=None, axis=alt.Axis(labelFontSize=13)),
        x=alt.X("recall:Q", scale=alt.Scale(domain=[0, 1.08]), axis=alt.Axis(format="%", values=[0, .2, .4, .6, .8, 1]),
                title="Recall on held-out flows"),
        tooltip=["class", alt.Tooltip("recall:Q", format=".1%")])
    bars = base.mark_bar(cornerRadiusEnd=5, height=22).encode(
        color=alt.condition("datum.kind == 'Benign'", alt.value(common.GOOD), alt.value(common.SERIES)))
    txt = base.mark_text(align="left", dx=6, color=common.INK, fontWeight="bold").encode(
        text=alt.Text("recall:Q", format=".1%"))
    st.altair_chart(common.style((bars + txt).properties(height=330)), width="stretch")
    st.caption("Flood attacks are caught almost perfectly; Web and brute-force attacks are the "
               "weak spot. See the write-up for why.")


def donut() -> None:
    df = pd.DataFrame({"verdict": ["Benign", "Malicious"], "flows": [benign, stats["threats"]]})
    arc = alt.Chart(df).mark_arc(innerRadius=78, outerRadius=118, stroke="white", strokeWidth=3).encode(
        theta="flows:Q",
        color=alt.Color("verdict:N", scale=alt.Scale(domain=["Benign", "Malicious"],
                                                     range=[common.GOOD, common.CRITICAL]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["verdict", alt.Tooltip("flows:Q", format=",")])
    mid = alt.Chart(pd.DataFrame({"t": [f"{stats['threat_pct']:.0f}%"]})).mark_text(
        size=34, fontWeight="bold", color=common.NAVY_DK).encode(text="t:N")
    sub = alt.Chart(pd.DataFrame({"t": ["threat share"]})).mark_text(
        size=12, dy=24, color=common.INK2).encode(text="t:N")
    st.altair_chart(common.style((arc + mid + sub).properties(height=300)), width="stretch")


if stats["total"] == 0:
    if rec:
        with common.card("recall"):
            common.card_title("Detection quality by class", "Benchmark: recall on held-out flows, "
                              "mean of 5 splits", "bars")
            recall_chart()
    st.stop()

left, right = st.columns([3, 2], gap="medium")
with left, common.card("recall"):
    common.card_title("Detection quality by class", "Benchmark: recall on held-out flows, "
                      "mean of 5 splits", "bars")
    if rec:
        recall_chart()
with right, common.card("donut"):
    common.card_title("Traffic composition", "Verdicts in the prediction history", "layers")
    donut()

left, right = st.columns([3, 2], gap="medium")
with left, common.card("mix"):
    common.card_title("Attack mix", "Flows flagged as malicious, by predicted class", "shield-alert")
    mix = pd.DataFrame([(c, stats["class_mix"].get(c, 0)) for c in C.CLASSES_8 if c != C.BENIGN],
                       columns=["class", "flows"])
    mix["share"] = mix["flows"] / max(1, mix["flows"].sum())
    if mix["flows"].sum() == 0:
        st.info("No attacks detected so far.")
    else:
        base = alt.Chart(mix).encode(
            y=alt.Y("class:N", sort="-x", title=None, axis=alt.Axis(labelFontSize=13)),
            x=alt.X("flows:Q", title="Flows flagged"),
            tooltip=["class", "flows", alt.Tooltip("share:Q", format=".1%")])
        bars = base.mark_bar(color=common.CRITICAL, cornerRadiusEnd=5, height=22)
        labels = base.mark_text(align="left", dx=6, color=common.INK, fontWeight="bold").encode(
            text="flows:Q")
        st.altair_chart(common.style((bars + labels).properties(height=300)), width="stretch")
with right, common.card("severity"):
    common.card_title("Threat severity", "Band of the threat score of every logged flow", "gauge")
    allp = log.search(limit=20000)
    sv = common.severity_of(allp["threat_score"]).value_counts().reindex(common.SEVERITY_ORDER, fill_value=0) \
        .rename_axis("severity").reset_index(name="flows")
    sv["share"] = sv["flows"] / max(1, sv["flows"].sum())
    sb = alt.Chart(sv).mark_bar(cornerRadiusEnd=5, height=26).encode(
        y=alt.Y("severity:N", sort=common.SEVERITY_ORDER, title=None, axis=alt.Axis(labelFontSize=13)),
        x=alt.X("flows:Q", title="Flows"),
        color=alt.Color("severity:N", scale=common.severity_scale(), legend=None),
        tooltip=["severity", alt.Tooltip("flows:Q", format=","), alt.Tooltip("share:Q", format=".1%")])
    st.altair_chart(common.style(sb.properties(height=300)), width="stretch")
    st.caption(f"Benign verdicts: {benign:,} · severity is a confidence band, not an impact rating.")

left, right = st.columns([3, 2], gap="medium")
with left, common.card("alerts"):
    common.card_title("Recent alerts", "The 15 newest flows flagged as malicious", "shield-alert")
    alerts = log.recent_alerts(15)
    if alerts.empty:
        st.info("No alerts yet.")
    else:
        st.dataframe(
            alerts[["ts", "source", "attack_class", "threat_score", "confidence", "true_label", "model"]],
            hide_index=True, width="stretch",
            column_config={
                "ts": st.column_config.DatetimeColumn("Time (UTC)", format="YYYY-MM-DD HH:mm:ss"),
                "attack_class": "Predicted class",
                "threat_score": st.column_config.ProgressColumn("Threat score", min_value=0.0,
                                                                max_value=1.0, format="%.2f"),
                "confidence": st.column_config.NumberColumn("Confidence", format="%.2f"),
                "true_label": "True class",
            })

with right, common.card("source"):
    common.card_title("By source", "Where the scored flows came from", "list")
    src = pd.DataFrame(sorted(stats["by_source"].items(), key=lambda x: -x[1]),
                       columns=["source", "flows"])
    st.dataframe(src, hide_index=True, width="stretch")

