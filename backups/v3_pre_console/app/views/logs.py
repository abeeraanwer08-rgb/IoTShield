"""Logs: search and export the SQLite prediction history."""

from datetime import date, datetime, time, timedelta, timezone

import streamlit as st

import common
from common import C

log = common.get_logger()

common.page_header("Prediction logs", f"Every prediction is stored in SQLite (`{log.path.name}`).",
                   "list")

with common.card("filters"):
    common.card_title("Filters", None, "list")
    f1, f2, f3, f4 = st.columns([2, 1, 2, 2])
    text = f1.text_input("Search", placeholder="model, class, source or true label")
    verdict = f2.selectbox("Verdict", ["All", "Malicious", "Benign"])
    classes = f3.multiselect("Predicted class", C.CLASSES_8)
    sources = f4.multiselect("Source", sorted(log.stats()["by_source"]))
    sev_sel = st.multiselect("Severity", common.SEVERITY_ORDER, placeholder="Any severity")
    d1, d2, _ = st.columns([1, 1, 2])
    start = d1.date_input("From", value=date.today() - timedelta(days=30))
    end = d2.date_input("To", value=date.today())

df = log.search(
    text=text or None, verdict=None if verdict == "All" else verdict,
    attack_classes=classes or None, sources=sources or None,
    since=datetime.combine(start, time.min, tzinfo=timezone.utc).isoformat(),
    until=datetime.combine(end, time.max, tzinfo=timezone.utc).isoformat(),
    limit=20000)

df.insert(4, "severity", common.severity_of(df["threat_score"]).to_numpy())
if sev_sel:
    df = df[df["severity"].isin(sev_sel)]
n_mal = int((df["verdict"] == "Malicious").sum()) if len(df) else 0
common.kpi_cards([
    dict(label="Matching predictions", value=f"{len(df):,}", icon="database", tone="navy",
         sub="newest first, up to 20,000"),
    dict(label="Benign", value=f"{len(df) - n_mal:,}", icon="shield-check", tone="green",
         sub="verdict: benign"),
    dict(label="Malicious", value=f"{n_mal:,}", icon="shield-alert", tone="red",
         sub="verdict: malicious"),
])

with common.card("table"):
    common.card_title("Prediction history", None, "file")
    st.dataframe(df.drop(columns=["features"]).style.map(
        lambda v: f"color: {common.SEVERITY_COLORS[v]}; font-weight: 700; "
                  f"background-color: {common.SEVERITY_BG[v]}", subset=["severity"]),
                 hide_index=True, width="stretch", height=480,
                 column_config={
                     "ts": st.column_config.DatetimeColumn("Time (UTC)", format="YYYY-MM-DD HH:mm:ss"),
                     "threat_score": st.column_config.ProgressColumn("threat score", min_value=0.0,
                                                                     max_value=1.0, format="%.2f"),
                     "confidence": st.column_config.NumberColumn(format="%.3f"),
                     "latency_ms": st.column_config.NumberColumn("ms", format="%.3f")})
    c1, c2 = st.columns([1, 3])
    c1.download_button("Export CSV", log.to_csv(df), "iotshield_predictions.csv", mime="text/csv",
                       type="primary", icon=":material/download:", disabled=df.empty)
    with c2.popover("Clear history", icon=":material/delete:"):
        st.write("Delete **every** logged prediction? This cannot be undone.")
        if st.button("Delete all", type="primary"):
            log.clear()
            st.rerun()
