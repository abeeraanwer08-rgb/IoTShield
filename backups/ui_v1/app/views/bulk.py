"""Bulk CSV: validate a file of flow records, score it, highlight threats, download."""

import hashlib
import io

import pandas as pd
import streamlit as st

import common
from common import C

det = common.detector()
log = common.get_logger()

st.title("Bulk CSV scoring")
st.caption("Upload flow records with CICIoT2023 column names. Only the features the model "
           f"uses are required ({len(det.selected)} for **{common.model_label(det)}**); "
           "extra columns such as a `label` are kept and ignored.")

c1, c2 = st.columns([3, 2], gap="large")
with c1:
    up = st.file_uploader("CSV file", type=["csv"])
with c2:
    st.write("")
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
    st.info("Upload a CSV or switch on the demo file.")
    st.stop()

X, report = det.validate(df)
st.subheader("Validation")
for level, msg in report.messages():
    getattr(st, level)(msg)
if not report.ok:
    st.stop()
if not report.messages():
    st.success(f"{report.n_rows:,} rows, all required columns present and numeric.")

res, total_ms = det.predict_matrix(X)
# a re-uploaded results file already has these columns: replace them
out = pd.concat([res, df.drop(columns=[c for c in res.columns if c in df]).reset_index(drop=True)],
                axis=1)
truth_col = C.GROUP_COL if C.GROUP_COL in df else None
if truth_col is None and C.LABEL_COL in df:
    out["true_class"] = df[C.LABEL_COL].map(
        lambda v: C.LABEL_TO_GROUP_CI.get(str(v).strip().lower()))
    truth_col = "true_class"

n, threats = len(out), int((out["verdict"] == "Malicious").sum())
st.subheader("Results")
m = st.columns(5 if truth_col else 4)
m[0].metric("Rows", f"{n:,}", border=True)
m[1].metric("Threats", f"{threats:,}", border=True)
m[2].metric("Threat share", f"{100 * threats / n:.1f} %", border=True)
rate = n / max(total_ms, 1e-6) * 1000
m[3].metric("Throughput", f"{rate / 1e6:.2f} M/s" if rate >= 1e6 else f"{rate / 1e3:.0f} k/s",
            border=True,
            help=f"Flows per second: the whole batch was scored in {total_ms:.1f} ms (single thread).")
if truth_col:
    acc = (out["attack_class"] == out[truth_col]).mean()
    m[4].metric("Accuracy vs labels", f"{100 * acc:.2f} %", border=True,
                help="The file has true labels, so predictions are checked against them.")

key = hashlib.sha1(raw + det.name.encode()).hexdigest()
logged = st.session_state.setdefault("bulk_logged", set())
if key not in logged:
    log.log_many(res, source="bulk", model=det.name, latency_ms=total_ms / n,
                 true_labels=out[truth_col] if truth_col else None)
    logged.add(key)
    st.toast(f"Logged {n:,} predictions from {name}")

only = st.toggle("Show threats only", value=False)
view = out[out["verdict"] == "Malicious"] if only else out
limit = 1000
lead = ["verdict", "attack_class", "threat_score", "confidence"] + ([truth_col] if truth_col else [])
cols = lead + [c for c in det.selected if c in view] + \
    [c for c in view.columns if c not in lead and c not in det.selected]
shown = view[cols].head(limit)


def highlight(row):
    color = "background-color: #fde7e7" if row["verdict"] == "Malicious" else ""
    return [color] * len(row)


st.dataframe(shown.style.apply(highlight, axis=1).format(precision=4), hide_index=True,
             width="stretch", height=420,
             column_config={"threat_score": st.column_config.ProgressColumn(
                 "threat_score", min_value=0.0, max_value=1.0, format="%.2f")})
if len(view) > limit:
    st.caption(f"Showing the first {limit:,} of {len(view):,} rows; the download has all of them.")
st.download_button("Download results CSV", out.to_csv(index=False).encode(),
                   file_name=f"iotshield_results_{name}", mime="text/csv", type="primary",
                   icon=":material/download:")
