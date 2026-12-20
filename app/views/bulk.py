"""Bulk CSV: validate a file of flow records, score it, highlight threats, download."""

import hashlib
import io

import altair as alt
import pandas as pd
import streamlit as st

import common
import explain_ui
from common import C

det = common.detector()
log = common.get_logger()

common.page_header(
    "Bulk CSV scoring",
    f"Score a file of flow records. Required: {len(det.selected)} feature columns "
    "(CICIoT2023 names); extra columns are ignored.", "file")

STEPS = ["Upload", "Validate", "Results"]
with common.card("upload"):
    common.card_title("Input file")
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        up = st.file_uploader("CSV file", type=["csv"], label_visibility="collapsed")
    with c2:
        use_demo = st.toggle("Use the held-out demo file (3,001 flows)", value=False)
        tmpl = common.holdout().head(5)[C.FEATURES].to_csv(index=False).encode()
        st.download_button("Download a 5-row template", tmpl, "iotshield_template.csv",
                           mime="text/csv", icon=":material/download:")

df, name = None, None
if up is not None:
    raw = up.getvalue()
    name = up.name
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:  # noqa: BLE001 - show any parse error to the user
        st.error(f"Could not read the file as CSV: {exc}")
elif use_demo:
    df, name = common.holdout(), "holdout_traffic.csv"
    raw = df.to_csv(index=False).encode()

if df is None:
    common.stepper(STEPS, 0)
    st.info("Upload a CSV or switch on the demo file.")
    with st.expander("Which columns are required?"):
        st.write(f"The {len(det.selected)} feature columns this model reads (CICIoT2023 names):")
        common.render('<div class="chip-row">' + "".join(
            f'<span class="fchip">{common.html.escape(f)}</span>' for f in det.selected) + "</div>")
        st.caption("Download the 5-row template above for a correctly formatted example.")
    st.stop()

X, report = det.validate(df)
common.stepper(STEPS, 1 if not report.ok else 2)
common.render('<div class="chip-row">'
              f'<span class="fchip">{common.html.escape(str(name))}</span>'
              f'<span class="fchip">{len(df):,} rows</span><span class="fchip">{df.shape[1]} columns</span>'
              f'<span class="fchip">{len(raw) / 1024:,.0f} KB</span></div>')
for level, msg in report.messages():
    getattr(st, level)(msg)
if not report.ok:
    st.stop()
if not report.messages():
    st.success(f"{report.n_rows:,} rows, all required columns present and numeric.")

res, total_ms = det.predict_matrix(X)
# a re-uploaded results file already has these columns: replace them
# (also drop severity / row: a downloaded results file can be uploaded again)
out = pd.concat([res, df.drop(columns=[c for c in [*res.columns, "severity", "row"] if c in df])
                 .reset_index(drop=True)], axis=1)
truth_col = C.GROUP_COL if C.GROUP_COL in df else None
if truth_col is None and C.LABEL_COL in df:
    out["true_class"] = df[C.LABEL_COL].map(
        lambda v: C.LABEL_TO_GROUP_CI.get(str(v).strip().lower()))
    truth_col = "true_class"

out.insert(1, "severity", common.severity_of(out["threat_score"]).to_numpy())
out.insert(0, "row", range(1, len(out) + 1))   # 1-based row number in the uploaded file
n, threats = len(out), int((out["verdict"] == "Malicious").sum())
rate = n / max(total_ms, 1e-6) * 1000
kp = [dict(label="Rows scored", value=f"{n:,}", icon="database", tone="navy", sub="in this file"),
      dict(label="Benign", value=f"{n - threats:,}", icon="shield-check", tone="green", sub="verdict: benign"),
      dict(label="Threats", value=f"{threats:,}", icon="shield-alert", tone="red",
           sub=f"{100 * threats / n:.1f} % of rows"),
      dict(label="Throughput", icon="zap", tone="navy",
           value=f"{rate / 1e6:.2f} M/s" if rate >= 1e6 else f"{rate / 1e3:.0f} k/s",
           sub="flows per second",
           help=f"Flows per second: the whole batch was scored in {total_ms:.1f} ms (single thread).")]
if truth_col:
    acc = (out["attack_class"] == out[truth_col]).mean()
    kp.append(dict(label="Accuracy vs labels", value=f"{100 * acc:.2f} %", icon="target", tone="navy",
                   sub="file has true labels",
                   help="The file has true labels, so predictions are checked against them."))
common.kpi_cards(kp)

key = hashlib.sha1(raw + det.name.encode()).hexdigest()
logged = st.session_state.setdefault("bulk_logged", set())
if key not in logged:
    log.log_many(res, source="bulk", model=det.name, latency_ms=total_ms / n,
                 true_labels=out[truth_col] if truth_col else None,
                 features=df[det.selected].reset_index(drop=True),
                 refs=[f"{name} · row {i}" for i in range(1, n + 1)])
    logged.add(key)
    st.toast(f"Logged {n:,} predictions from {name}")

t_res, t_charts = st.tabs(["Results table", "Charts"])

with t_charts:
    d1, d2 = st.columns([3, 2], gap="medium")
    with d1, common.card("dist"):
        common.card_title("Predicted classes", "Benign in green, every attack class in red")
        dist = out["attack_class"].value_counts().reindex(C.CLASSES_8, fill_value=0) \
            .rename_axis("class").reset_index(name="flows")
        bars = alt.Chart(dist).encode(
            y=alt.Y("class:N", sort=C.CLASSES_8, title=None, axis=alt.Axis(labelFontSize=12)),
            x=alt.X("flows:Q", title="Flows"), tooltip=["class", alt.Tooltip("flows:Q", format=",")])
        st.altair_chart(common.style((
            bars.mark_bar(cornerRadiusEnd=3, height=14).encode(
                color=alt.condition("datum['class'] == 'Benign'", alt.value(common.GOOD),
                                    alt.value(common.CRITICAL)))
            + bars.mark_text(align="left", dx=6, color=common.INK, fontWeight="bold").encode(
                text=alt.Text("flows:Q", format=","))).properties(height=220)), width="stretch")
    with d2, common.card("sev"):
        common.card_title("Threat severity", "Band of each flow's threat score")
        sv = out["severity"].value_counts().reindex(common.SEVERITY_ORDER, fill_value=0) \
            .rename_axis("severity").reset_index(name="flows")
        sv["share"] = sv["flows"] / max(1, sv["flows"].sum())
        sb = alt.Chart(sv).mark_bar(cornerRadiusEnd=3, height=16).encode(
            y=alt.Y("severity:N", sort=common.SEVERITY_ORDER, title=None, axis=alt.Axis(labelFontSize=12)),
            x=alt.X("flows:Q", title="Flows"),
            color=alt.Color("severity:N", scale=common.severity_scale(), legend=None),
            tooltip=["severity", alt.Tooltip("flows:Q", format=","), alt.Tooltip("share:Q", format=".1%")])
        st.altair_chart(common.style(sb.properties(height=220)), width="stretch")


with t_res:
    f1, f2, f3 = st.columns([1, 2, 2], vertical_alignment="bottom")
    only = f1.toggle("Threats only", value=False)
    cls_sel = f2.multiselect("Predicted class", C.CLASSES_8, placeholder="Any class",
                             label_visibility="collapsed")
    view = out[out["verdict"] == "Malicious"] if only else out
    if cls_sel:
        view = view[view["attack_class"].isin(cls_sel)]
    limit = 1000
    lead = ["row", "verdict", "severity", "attack_class", "threat_score", "confidence"] \
        + ([truth_col] if truth_col else [])
    cols = lead + [c for c in det.selected if c in view] + \
        [c for c in view.columns if c not in lead and c not in det.selected]
    shown = view[cols].head(limit).reset_index(drop=True)

    def highlight(row):
        color = "background-color: #fdecee" if row["verdict"] == "Malicious" else ""
        return [color] * len(row)

    def sev_cell(v):
        return (f"color: {common.SEVERITY_COLORS[v]}; font-weight: 700; "
                f"background-color: {common.SEVERITY_BG[v]}")

    event = st.dataframe(shown.style.apply(highlight, axis=1).map(sev_cell, subset=["severity"])
                         .format(precision=4), hide_index=True, width="stretch", height=420,
                         on_select="rerun", selection_mode="single-row", key="bulk_table",
                         column_config={"threat_score": st.column_config.ProgressColumn(
                             "threat_score", min_value=0.0, max_value=1.0, format="%.2f")})
    picked = event.selection.rows
    threat_rows = out.index[out["verdict"] == "Malicious"]
    first_threat = int(out.loc[threat_rows[0], "row"]) if len(threat_rows) else 1
    b0, b1, b2 = st.columns([1.2, 2, 3], vertical_alignment="bottom")
    typed = b0.number_input("Row number", min_value=1, max_value=int(n), value=min(first_threat, int(n)),
                            step=1, key=f"bulk_row_{name}_{n}",
                            help="Type the row to explain. A row ticked in the table is used instead.")
    row_no = int(shown.iloc[picked[0]]["row"]) if picked else int(typed)
    if b1.button(f"Explain row {row_no}", icon=":material/lightbulb:", type="primary"):
        r = out.iloc[row_no - 1]
        src = df.iloc[row_no - 1]
        explain_ui.open_explanation(
            {f: src[f] for f in det.selected},
            record_id=f"{name}#{row_no}", source=f"{name} · row {row_no}",
            actual=str(r[truth_col]) if truth_col and pd.notna(r[truth_col]) else None,
            actual_note="not in this file",
            full_record={f: src[f] for f in C.FEATURES if f in src.index})
    b2.caption("Type a row number, or tick the box at the left of a row in the table. "
               + (f"Showing the first {limit:,} of {len(view):,} rows; the download has all of them."
                  if len(view) > limit else f"{len(view):,} rows shown."))
    st.download_button("Download results CSV", out.to_csv(index=False).encode(),
                       file_name=f"iotshield_results_{name}", mime="text/csv", type="primary",
                       icon=":material/download:")
