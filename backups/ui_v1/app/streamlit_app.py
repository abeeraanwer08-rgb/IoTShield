"""IoTShield Streamlit app: `streamlit run app/streamlit_app.py`."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402

st.set_page_config(page_title="IoTShield", page_icon=":material/shield:", layout="wide")

VIEWS = Path(__file__).resolve().parent / "views"
pages = [
    st.Page(VIEWS / "dashboard.py", title="Dashboard", icon=":material/dashboard:", default=True),
    st.Page(VIEWS / "single.py", title="Single prediction", icon=":material/target:"),
    st.Page(VIEWS / "bulk.py", title="Bulk CSV", icon=":material/table_view:"),
    st.Page(VIEWS / "replay.py", title="Traffic replay", icon=":material/play_circle:"),
    st.Page(VIEWS / "compare.py", title="Model comparison", icon=":material/compare_arrows:"),
    st.Page(VIEWS / "explain.py", title="Explainability", icon=":material/account_tree:"),
    st.Page(VIEWS / "logs.py", title="Logs", icon=":material/history:"),
]
common.inject_css()
page = st.navigation(pages)

with st.sidebar:
    st.markdown("### :material/shield: IoTShield")
    st.caption("Lightweight intrusion detection for IoT gateways · CICIoT2023")
    reg = common.registry()
    files = [m["file"] for m in reg["models"]]
    names = {m["file"]: m["name"] + (" ★" if m["default"] else "") for m in reg["models"]}
    if "model_file" not in st.session_state:
        st.session_state["model_file"] = reg["default"]
    st.selectbox("Detector model", files, format_func=names.get, key="model_file",
                 help="★ = default: best macro-F1 within 100 KB and 1 ms. "
                      "'no IAT' models never see the IAT feature.")
    meta = next(m for m in reg["models"] if m["file"] == st.session_state["model_file"])
    st.caption(
        f"{meta['n_features']} features · {common.fmt_kb(meta['size_kb'])} · "
        f"{meta['latency_ms']:.3f} ms/flow  \n"
        f"macro-F1 {meta['f1_macro']:.3f} · accuracy {meta['accuracy']:.3f} "
        "(mean of 5 splits)")

page.run()
