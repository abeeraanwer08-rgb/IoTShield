"""Traffic replay: play held-out recorded flows through the detector at a chosen speed."""

import altair as alt
import pandas as pd
import streamlit as st

import common
import explain_ui
from common import C

det = common.detector()
log = common.get_logger()
hold = common.holdout()
TICK = 0.5  # seconds between screen updates

common.page_header("Traffic replay",
                   "Held-out recorded flows (split-0 test rows, never seen in training) are scored "
                   "one at a time, as a gateway would see them.", "activity")

ss = st.session_state
ss.setdefault("rp_running", False)
ss.setdefault("rp_pos", 0)
ss.setdefault("rp_rows", [])

with common.card("controls"):
    c1, c2, c3, c4, c5 = st.columns([1, 1, 1, 3, 2], vertical_alignment="bottom")
    start = c1.button("Start" if ss.rp_pos == 0 else "Resume", type="primary",
                      icon=":material/play_arrow:", disabled=ss.rp_running, width="stretch")
    pause = c2.button("Pause", icon=":material/pause:", disabled=not ss.rp_running, width="stretch")
    reset = c3.button("Reset", icon=":material/restart_alt:", width="stretch")
    speed = c4.select_slider("Speed (flows / second)", [1, 2, 5, 10, 20, 50, 100, 200, 500],
                             value=20, key="rp_speed")
    to_log = c5.toggle("Log to history", value=True, key="rp_log")
if start:
    ss.rp_running = True
    st.rerun()
if pause:
    ss.rp_running = False
    st.rerun()
if reset:
    ss.rp_running, ss.rp_pos, ss.rp_rows = False, 0, []
    st.rerun()

@st.fragment(run_every=TICK if ss.rp_running else None)
def live() -> None:
    if ss.rp_running:
        n = max(1, int(round(ss.rp_speed * TICK)))
        batch = hold.iloc[ss.rp_pos: ss.rp_pos + n]
        new = []
        for i, row in batch.iterrows():
            p = det.predict_one(row)
            new.append({"flow": i + 1, "time": pd.Timestamp.now(tz="UTC"),
                        "verdict": p.verdict, "attack_class": p.attack_class,
                        "threat_score": p.threat_score, "confidence": p.confidence,
                        "latency_ms": p.latency_ms, "true_class": row[C.GROUP_COL],
                        "true_label": row[C.LABEL_COL]})
        ss.rp_rows.extend(new)
        ss.rp_pos += len(batch)
        if ss.rp_log and new:
            res = pd.DataFrame(new)
            log.log_many(res, source="replay", model=det.name, latency_ms=res["latency_ms"],
                         true_labels=res["true_class"],
                         features=batch[det.selected].reset_index(drop=True),
                         refs=[f"replay flow #{f} (holdout_traffic.csv row {f})" for f in res["flow"]])
        if ss.rp_pos >= len(hold):
            ss.rp_running = False
            st.rerun()

    rows = pd.DataFrame(ss.rp_rows)
    seen = len(rows)
    alerts = rows[rows["verdict"] == "Malicious"] if seen else rows
    acc = (rows["attack_class"] == rows["true_class"]).mean() if seen else None
    common.kpi_cards([
        dict(label="Flows replayed", value=f"{seen:,}", icon="activity", tone="navy",
             sub=f"of {len(hold):,} held-out flows"),
        dict(label="Alerts", value=f"{len(alerts):,}", icon="shield-alert", tone="red",
             sub="predicted malicious"),
        dict(label="Threat share", value=f"{100 * len(alerts) / seen:.1f} %" if seen else "—",
             icon="percent", tone="navy", sub="of replayed flows"),
        dict(label="Median latency", value=f"{rows['latency_ms'].median():.2f} ms" if seen else "—",
             icon="clock", tone="navy", sub="per flow"),
        dict(label="Correct", value=f"{100 * acc:.1f} %" if seen else "—", icon="target",
             tone="green", sub="vs true labels"),
    ])
    st.progress(seen / len(hold))
    if not seen:
        st.info("Press **Start** to begin the replay.")
        return

    rows["severity"] = common.severity_of(rows["threat_score"]).to_numpy()
    alerts = rows[rows["verdict"] == "Malicious"]
    last = rows.iloc[-1]

    top_l, top_r = st.columns([1, 1], gap="medium")
    with top_l:
        st.caption(f"Latest flow: #{int(last['flow'])} (true class {last['true_class']})")
        common.verdict_block(last["verdict"], last["attack_class"], float(last["threat_score"]))
    with top_r, common.card("strip"):
        common.card_title("Traffic strip", "The last 120 flows, oldest to newest. Each square is one "
                          "flow, coloured by severity; hover for details.", "activity")
        cells = "".join(
            f'<span class="cell" style="background:{common.SEVERITY_COLORS[r.severity]}" '
            f'title="flow {int(r.flow)} · {common.html.escape(str(r.attack_class))} · '
            f'{r.severity} · score {r.threat_score:.2f}"></span>' for r in rows.tail(120).itertuples())
        legend = "".join(f'<span class="lg"><i style="background:{common.SEVERITY_COLORS[n]}"></i>{n}</span>'
                         for n in common.SEVERITY_ORDER)
        common.render(f'<div class="strip">{cells}</div><div class="legend">{legend}</div>')

    recent = rows.tail(300)
    with common.card("stream"):
        common.card_title("Threat score over time", "Last 300 flows, coloured by severity. "
                          "Drag on the chart area to inspect, hover a point for its details.", "trend")
        base = alt.Chart(recent).encode(x=alt.X("flow:Q", title="Flow #"))
        line = base.mark_line(color="#C9D6EE", strokeWidth=1.4).encode(
            y=alt.Y("threat_score:Q", scale=alt.Scale(domain=[0, 1.04]), title="Threat score"))
        dots = base.mark_point(filled=True, opacity=0.95, stroke="white", strokeWidth=1).encode(
            y="threat_score:Q",
            size=alt.condition("datum.verdict == 'Malicious'", alt.value(70), alt.value(34)),
            color=alt.Color("severity:N", scale=common.severity_scale(),
                            legend=alt.Legend(orient="bottom", title="Severity")),
            tooltip=["flow", "attack_class", "severity", "true_class",
                     alt.Tooltip("threat_score:Q", format=".2f")])
        st.altair_chart(common.style((line + dots).properties(height=360)), width="stretch")

    left, right = st.columns([3, 2], gap="medium")
    with left, common.card("live"):
        common.card_title("Live alerts", "Newest first", "shield-alert")
        st.dataframe(alerts.iloc[::-1].head(12)[["flow", "severity", "attack_class", "threat_score",
                                                 "true_class", "true_label", "latency_ms"]]
                     .style.map(lambda v: f"color: {common.SEVERITY_COLORS[v]}; font-weight: 700; "
                                          f"background-color: {common.SEVERITY_BG[v]}",
                                subset=["severity"]),
                     hide_index=True, width="stretch",
                     column_config={
                         "threat_score": st.column_config.ProgressColumn(
                             "threat score", min_value=0.0, max_value=1.0, format="%.2f"),
                         "latency_ms": st.column_config.NumberColumn("ms", format="%.3f")})
    with right, common.card("byclass"):
        common.card_title("Alerts by predicted class", None, "bars")
        mix = alerts["attack_class"].value_counts().reindex(
            [c for c in C.CLASSES_8 if c != C.BENIGN], fill_value=0).rename_axis("class") \
            .reset_index(name="alerts")
        bars = alt.Chart(mix).mark_bar(color=common.CRITICAL, cornerRadiusEnd=5, height=18).encode(
            y=alt.Y("class:N", sort=None, title=None), x=alt.X("alerts:Q", title=None),
            tooltip=["class", "alerts"])
        st.altair_chart(common.style(bars.properties(height=250)), width="stretch")

live()

# --- explain any replayed flow (outside the live fragment, so it is stable while you read) ----
seen = len(ss.rp_rows)
if seen and not ss.rp_running:
    with common.card("explain"):
        common.card_title("Explain a flow", "Pick any replayed flow, benign or malicious, and see why the "
                          "model decided what it did.")
        alert_flows = [r["flow"] for r in ss.rp_rows if r["verdict"] == "Malicious"]
        e1, e2, e3 = st.columns([1, 3, 1], vertical_alignment="bottom")
        flow_no = e1.number_input("Flow #", 1, seen, value=int(alert_flows[-1] if alert_flows else seen),
                                  key="rp_explain_flow")
        info = ss.rp_rows[flow_no - 1]
        e2.caption(f"Flow #{flow_no}: predicted **{info['attack_class']}** · actual **{info['true_class']}** "
                   f"· threat score {info['threat_score']:.2f} · {common.severity(info['threat_score'])}")
        if e3.button("Explain prediction", icon=":material/lightbulb:", type="primary",
                     key="rp_explain_btn", width="stretch"):
            src = hold.loc[flow_no - 1]
            explain_ui.open_explanation(
                {f: src[f] for f in det.selected}, record_id=f"REPLAY-{flow_no:05d}",
                source=f"Traffic replay · holdout_traffic.csv row {flow_no}",
                actual=str(src[C.GROUP_COL]), full_record={f: src[f] for f in C.FEATURES})
elif seen:
    st.caption("Pause the replay to explain a flow.")
