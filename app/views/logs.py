"""Logs: search and export the SQLite prediction history."""

import json
from datetime import date, datetime, time, timedelta, timezone

import streamlit as st

import common
import explain_ui
from common import C

log = common.get_logger()

common.page_header("Detection logs", f"Every prediction is stored in SQLite (`{log.path.name}`). "
                   "Select a record to see why the model decided what it did.", "list")

with common.card("filters"):
    f1, f2, f3, f4, f5, f6, f7 = st.columns([2, 1.1, 1.5, 1.5, 1.5, 1.5, 1.5], gap="small")
    text = f1.text_input("Search", placeholder="model, class, source, true label")
    verdict = f2.selectbox("Verdict", ["All", "Malicious", "Benign"])
    classes = f3.multiselect("Predicted class", C.CLASSES_8, placeholder="Any class")
    sources = f4.multiselect("Source", sorted(log.stats()["by_source"]), placeholder="Any source")
    sev_sel = f5.multiselect("Severity", common.SEVERITY_ORDER, placeholder="Any severity")
    start = f6.date_input("From", value=date.today() - timedelta(days=30))
    end = f7.date_input("To", value=date.today())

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
    common.card_title("Prediction history")
    table = df.drop(columns=["features"]).reset_index(drop=True)
    event = st.dataframe(table.style.map(
        lambda v: f"color: {common.SEVERITY_COLORS[v]}; font-weight: 700; "
                  f"background-color: {common.SEVERITY_BG[v]}", subset=["severity"]),
                 hide_index=True, width="stretch", height=440,
                 on_select="rerun", selection_mode="single-row", key="logs_table",
                 column_config={
                     "ts": st.column_config.DatetimeColumn("Time (UTC)", format="YYYY-MM-DD HH:mm:ss"),
                     "threat_score": st.column_config.ProgressColumn("threat score", min_value=0.0,
                                                                     max_value=1.0, format="%.2f"),
                     "confidence": st.column_config.NumberColumn(format="%.3f"),
                     "latency_ms": st.column_config.NumberColumn("ms", format="%.3f")})
    picked = event.selection.rows
    c0, c3, c1, c2 = st.columns([1.2, 1.6, 1.2, 2.6], vertical_alignment="bottom")
    typed = c0.number_input("Record ID", min_value=1, value=int(table["id"].iloc[0]) if len(table) else 1,
                            step=1, key="logs_explain_id",
                            help="Type an id from the table. A row ticked in the table is used instead.")
    rid = int(table.iloc[picked[0]]["id"]) if picked else int(typed)
    if c3.button(f"Explain {rid}", icon=":material/lightbulb:", type="primary"):
        if rid not in set(df["id"]):
            st.warning(f"No logged prediction has id {rid} with the current filters.")
        else:
            rec = df[df["id"] == rid].iloc[0]
            file = next((m["file"] for m in common.registry()["models"] if m["name"] == rec["model"]), None)
            if not rec["features"]:
                st.warning("This record was logged before feature values were stored, so it cannot be explained.")
            elif file is None:
                st.warning(f"The model **{rec['model']}** that made this prediction is not installed.")
            else:
                explain_ui.open_explanation(
                    json.loads(rec["features"]), model_file=file, record_id=f"IS-{rid:06d}",
                    source=f"{rec['source']}" + (f" · {rec['ref']}" if rec["ref"] else ""),
                    actual=rec["true_label"] if isinstance(rec["true_label"], str) else None,
                    actual_note="not recorded")
    c1.download_button("Export CSV", log.to_csv(df), "iotshield_predictions.csv", mime="text/csv",
                       icon=":material/download:", disabled=df.empty)
    with c2.popover("Clear history", icon=":material/delete:"):
        st.write("Delete **every** logged prediction? This cannot be undone.")
        if st.button("Delete all", type="primary"):
            log.clear()
            st.rerun()
