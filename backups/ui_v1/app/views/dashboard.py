"""Dashboard: totals, threat share, attack mix and recent alerts."""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import common
from common import C

det = common.detector()
log = common.get_logger()

m = det.bundle.get("metrics", {})
prof = det.bundle.get("profile", {})
rec = m.get("per_class_recall", {})
flood = [rec[c] for c in ("DDoS", "DoS", "Mirai") if c in rec]
common.hero(
    "IoTShield · IoT intrusion detection at the edge",
    "Detects DDoS, DoS, Mirai, recon, web, brute-force and spoofing attacks from flow "
    f"features, using the {det.name} model.",
    [("model size", common.fmt_kb(prof.get("size_kb", 0))),
     ("per flow", f"{prof.get('latency_ms_median', 0):.2f} ms"),
     ("recall on DDoS / DoS / Mirai", f"{100 * min(flood):.1f} %" if flood else "n/a"),
     ("macro-F1 (8 classes)", f"{100 * m.get('f1_macro', {}).get('mean', 0):.1f} %")])

with st.expander("What this model is good and bad at (benchmark, 5 splits)", expanded=False):
    if rec:
        cap = pd.DataFrame({"class": list(rec), "recall": list(rec.values())})
        cap["tier"] = cap["recall"].map(lambda v: "≥ 95 %" if v >= 0.95 else
                                        ("80–95 %" if v >= 0.8 else "< 80 %"))
        base = alt.Chart(cap).encode(
            y=alt.Y("class:N", sort=C.CLASSES_8, title=None),
            x=alt.X("recall:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"),
                    title="Recall on held-out flows"),
            tooltip=["class", alt.Tooltip("recall:Q", format=".1%")])
        bars = base.mark_bar(cornerRadiusEnd=4, height=16, color=common.SERIES)
        txt = base.mark_text(align="left", dx=4, color="#191919").encode(
            text=alt.Text("recall:Q", format=".1%"))
        st.altair_chart(common.style((bars + txt).properties(height=260)), width="stretch")
        st.caption("Flood attacks are caught almost perfectly; Web and brute-force attacks are "
                   "the weak spot. See the write-up for why.")

st.subheader("Live activity")
stats = log.stats()
if stats["total"] == 0:
    with st.container(border=True):
        st.markdown("**No predictions logged yet.** Score some flows on the other pages, "
                    "or fill the history with held-out traffic now.")
        if st.button("Score 500 held-out flows", icon=":material/bolt:", type="primary"):
            hold = common.holdout().sample(500, random_state=int(np.random.default_rng().integers(1e6)))
            X, _ = det.validate(hold)
            res, total_ms = det.predict_matrix(X)
            log.log_many(res, source="dashboard-seed", model=det.name,
                         latency_ms=total_ms / len(res), true_labels=hold[C.GROUP_COL])
            st.rerun()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Flows scored", f"{stats['total']:,}", border=True)
c2.metric("Threats flagged", f"{stats['threats']:,}", border=True)
c3.metric("Threat share", f"{stats['threat_pct']:.1f} %", border=True)
lat = stats["avg_latency_ms"]
c4.metric("Mean latency / flow", "—" if lat is None else f"{lat:.3f} ms", border=True,
          help="Single predictions are timed one by one; bulk and replay batches report "
               "batch time divided by rows.")

if stats["total"]:
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Attack mix")
        mix = pd.DataFrame([(c, stats["class_mix"].get(c, 0)) for c in C.CLASSES_8 if c != C.BENIGN],
                           columns=["class", "flows"])
        mix["share"] = mix["flows"] / max(1, mix["flows"].sum())
        if mix["flows"].sum() == 0:
            st.info("No attacks detected so far.")
        else:
            base = alt.Chart(mix).encode(
                y=alt.Y("class:N", sort="-x", title=None),
                x=alt.X("flows:Q", title="Flows flagged"),
                tooltip=["class", "flows", alt.Tooltip("share:Q", format=".1%")])
            bars = base.mark_bar(color=common.SERIES, cornerRadiusEnd=4, height=18)
            labels = base.mark_text(align="left", dx=4, color="#191919").encode(text="flows:Q")
            st.altair_chart(common.style((bars + labels).properties(height=260)), width="stretch")
    with right:
        st.subheader("By source")
        src = pd.DataFrame(sorted(stats["by_source"].items(), key=lambda x: -x[1]),
                           columns=["source", "flows"])
        st.dataframe(src, hide_index=True, width="stretch")
        st.caption(f"Benign verdicts: {stats['class_mix'].get(C.BENIGN, 0):,}")

    st.subheader("Recent alerts")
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
