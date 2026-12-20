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
    "Dashboard",
    f"Live activity and detector facts · detector: **{det.name}**.",
    "gauge")

common.notice(
    "**Read the model numbers with care.** They come from random row splits of one recorded dataset, and the "
    "**IAT** feature acts almost like a capture identifier, so results on a new network are likely lower "
    "(see *About this detector* in the sidebar).",
    tone="amber", ico="gauge")

m = det.bundle.get("metrics", {})
prof = det.bundle.get("profile", {})
rec = m.get("per_class_recall", {})
flood = [rec[c] for c in ("DDoS", "DoS", "Mirai") if c in rec]
stats = log.stats()
benign = stats["class_mix"].get(C.BENIGN, 0)
lat = stats["avg_latency_ms"]

# --- quick actions ------------------------------------------------------------------------------
qa = st.columns([1, 1, 1, 1, 2], gap="small")
qa[0].page_link("views/single.py", label="Analyze one flow", icon=":material/target:")
qa[1].page_link("views/bulk.py", label="Upload a CSV", icon=":material/upload_file:")
qa[2].page_link("views/replay.py", label="Replay traffic", icon=":material/play_circle:")
if qa[3].button("Score 500 samples", icon=":material/bolt:", help="Adds 500 held-out flows to the history"):
    hold = common.holdout().sample(500, random_state=int(np.random.default_rng().integers(1e6)))
    X, _ = det.validate(hold)
    res, total_ms = det.predict_matrix(X)
    log.log_many(res, source="dashboard-seed", model=det.name,
                 latency_ms=total_ms / len(res), true_labels=hold[C.GROUP_COL])
    st.rerun()

tab_live, tab_model = st.tabs(["Live activity", "Detector info"])


def recall_chart() -> None:
    cap = pd.DataFrame({"class": list(rec), "recall": list(rec.values())})
    cap["kind"] = np.where(cap["class"] == C.BENIGN, "Benign", "Attack")
    base = alt.Chart(cap).encode(
        y=alt.Y("class:N", sort=C.CLASSES_8, title=None, axis=alt.Axis(labelFontSize=12)),
        x=alt.X("recall:Q", scale=alt.Scale(domain=[0, 1.1]), axis=alt.Axis(format="%", values=[0, .2, .4, .6, .8, 1]),
                title="Recall on held-out flows"),
        tooltip=["class", alt.Tooltip("recall:Q", format=".1%")])
    bars = base.mark_bar(cornerRadiusEnd=3, height=14).encode(
        color=alt.condition("datum.kind == 'Benign'", alt.value(common.GOOD), alt.value(common.SERIES)))
    txt = base.mark_text(align="left", dx=5, color=common.INK, fontSize=11, fontWeight="bold").encode(
        text=alt.Text("recall:Q", format=".1%"))
    st.altair_chart(common.style((bars + txt).properties(height=230)), width="stretch")


def donut() -> None:
    df = pd.DataFrame({"verdict": ["Benign", "Malicious"], "flows": [benign, stats["threats"]]})
    arc = alt.Chart(df).mark_arc(innerRadius=48, outerRadius=76, stroke="white", strokeWidth=2).encode(
        theta="flows:Q",
        color=alt.Color("verdict:N", scale=alt.Scale(domain=["Benign", "Malicious"],
                                                     range=[common.GOOD, common.CRITICAL]),
                        legend=alt.Legend(orient="right", title=None)),
        tooltip=["verdict", alt.Tooltip("flows:Q", format=",")])
    mid = alt.Chart(pd.DataFrame({"t": [f"{stats['threat_pct']:.0f}%"]})).mark_text(
        size=22, fontWeight="bold", color=common.NAVY_DK).encode(text="t:N")
    st.altair_chart(common.style((arc + mid).properties(height=200)), width="stretch")


# ===================================== live activity ============================================
with tab_live:
    if stats["total"] == 0:
        common.notice("No predictions logged yet. Use **Score 500 samples** above, or score flows on the "
                      "other pages: everything you run is recorded here.", tone="navy")
    common.kpi_cards([
        dict(label="Flows scored", value=f"{stats['total']:,}", sub="all sources"),
        dict(label="Benign", value=f"{benign:,}", tone="green", sub="verdict: benign"),
        dict(label="Threats", value=f"{stats['threats']:,}", tone="red", sub="verdict: malicious"),
        dict(label="Threat share", value=f"{stats['threat_pct']:.1f} %", sub="of scored flows"),
        dict(label="Mean latency", value="n/a" if lat is None else f"{lat:.3f} ms", sub="per flow, as logged",
             help="Single predictions are timed one by one; bulk and replay batches report "
                  "batch time divided by rows."),
    ])
    if stats["total"]:
        left, right = st.columns([3, 2], gap="small")
        with left, common.card("alerts"):
            common.card_title("Recent alerts", "Newest flows flagged as malicious")
            alerts = log.recent_alerts(12)
            if alerts.empty:
                st.info("No alerts yet.")
            else:
                alerts = alerts.assign(severity=common.severity_of(alerts["threat_score"]).values)
                st.dataframe(
                    alerts[["ts", "source", "attack_class", "severity", "threat_score", "true_label"]],
                    hide_index=True, width="stretch", height=300,
                    column_config={
                        "ts": st.column_config.DatetimeColumn("Time (UTC)", format="HH:mm:ss"),
                        "attack_class": "Predicted",
                        "threat_score": st.column_config.ProgressColumn("Threat", min_value=0.0,
                                                                        max_value=1.0, format="%.2f"),
                        "true_label": "True class",
                    })
        with right, common.card("donut"):
            common.card_title("Verdicts", "Benign vs malicious in the history")
            donut()

        c1, c2, c3 = st.columns(3, gap="small")
        with c1, common.card("mix"):
            common.card_title("Attack mix", "Flagged flows by predicted class")
            mix = pd.DataFrame([(c, stats["class_mix"].get(c, 0)) for c in C.CLASSES_8 if c != C.BENIGN],
                               columns=["class", "flows"])
            mix["share"] = mix["flows"] / max(1, mix["flows"].sum())
            if mix["flows"].sum() == 0:
                st.info("No attacks detected so far.")
            else:
                base = alt.Chart(mix).encode(
                    y=alt.Y("class:N", sort="-x", title=None, axis=alt.Axis(labelFontSize=12)),
                    x=alt.X("flows:Q", title=None),
                    tooltip=["class", "flows", alt.Tooltip("share:Q", format=".1%")])
                bars = base.mark_bar(color=common.CRITICAL, cornerRadiusEnd=3, height=14)
                labels = base.mark_text(align="left", dx=5, color=common.INK, fontSize=11,
                                        fontWeight="bold").encode(text="flows:Q")
                st.altair_chart(common.style((bars + labels).properties(height=210)), width="stretch")
        with c2, common.card("severity"):
            common.card_title("Threat severity", "Confidence band of each logged flow")
            allp = log.search(limit=20000)
            sv = common.severity_of(allp["threat_score"]).value_counts() \
                .reindex(common.SEVERITY_ORDER, fill_value=0).rename_axis("severity").reset_index(name="flows")
            sv["share"] = sv["flows"] / max(1, sv["flows"].sum())
            sb = alt.Chart(sv).mark_bar(cornerRadiusEnd=3, height=16).encode(
                y=alt.Y("severity:N", sort=common.SEVERITY_ORDER, title=None, axis=alt.Axis(labelFontSize=12)),
                x=alt.X("flows:Q", title=None),
                color=alt.Color("severity:N", scale=common.severity_scale(), legend=None),
                tooltip=["severity", alt.Tooltip("flows:Q", format=","), alt.Tooltip("share:Q", format=".1%")])
            st.altair_chart(common.style(sb.properties(height=210)), width="stretch")
        with c3, common.card("source"):
            common.card_title("By source", "Where scored flows came from")
            src = pd.DataFrame(sorted(stats["by_source"].items(), key=lambda x: -x[1]),
                               columns=["source", "flows"])
            st.dataframe(src, hide_index=True, width="stretch", height=210)

# ===================================== model benchmark ==========================================
with tab_model:
    common.kpi_cards([
        dict(label="Model size", value=common.fmt_kb(prof.get("size_kb", 0)), sub="compressed pipeline"),
        dict(label="Latency / flow", value=f"{prof.get('latency_ms_median', 0):.2f} ms", sub="median, 1 thread"),
        dict(label="Flood recall", value=f"{100 * min(flood):.1f} %" if flood else "n/a", tone="green",
             sub="lowest of DDoS / DoS / Mirai"),
        dict(label="Macro-F1", value=f"{100 * m.get('f1_macro', {}).get('mean', 0):.1f} %",
             sub="8 classes, mean of 5 splits"),
    ])
    if rec:
        with common.card("recall"):
            common.card_title("Detection quality by class", "Recall on held-out flows, mean of 5 splits. "
                              "Floods are caught almost perfectly; Web and brute force are the weak spot.")
            recall_chart()
    imp = det.global_importance().head(10)
    with common.card("importance"):
        common.card_title("Features the model relies on most", "Across all flows, for the active detector. "
                          "For one record, use Explain prediction.")
        bars = alt.Chart(imp).mark_bar(color=common.SERIES, height=14, cornerRadiusEnd=3).encode(
            y=alt.Y("feature:N", sort=None, title=None, axis=alt.Axis(labelOverlap=False)),
            x=alt.X("importance:Q", title=imp["kind"].iloc[0].capitalize()),
            tooltip=["feature", alt.Tooltip("importance:Q", format=".4f")])
        st.altair_chart(common.style(bars.properties(height=26 * len(imp) + 60)), width="stretch")
        if "IAT" in imp["feature"].tolist()[:3]:
            st.caption("IAT ranks near the top. In this dataset it behaves almost like a capture "
                       "identifier, so part of the accuracy may not carry over to other networks.")
