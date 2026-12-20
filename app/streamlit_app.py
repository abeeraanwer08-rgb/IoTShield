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
    st.Page(VIEWS / "logs.py", title="Detection logs", icon=":material/history:"),
]
ASSETS = Path(__file__).resolve().parent / "assets"
st.logo(str(ASSETS / "logo.svg"), icon_image=str(ASSETS / "icon.svg"), size="large")
common.inject_css()
page = st.navigation(pages)

with st.sidebar:
    reg = common.registry()
    files = [m["file"] for m in reg["models"]]
    names = {m["file"]: m["name"] + (" ★" if m["default"] else "") for m in reg["models"]}
    if "model_file" not in st.session_state:
        st.session_state["model_file"] = reg["default"]
    common.render('<div class="side-label">Active detector</div>')
    st.selectbox("Detector model", files, format_func=names.get, key="model_file",
                 label_visibility="collapsed",
                 help="★ = default: best macro-F1 within 100 KB and 1 ms. "
                      "'no IAT' models never see the IAT feature.")
    meta = next(m for m in reg["models"] if m["file"] == st.session_state["model_file"])
    specs = [(str(meta["n_features"]), "features"), (common.fmt_kb(meta["size_kb"]), "size"),
             (f"{meta['latency_ms']:.2f} ms", "per flow"), (f"{meta['f1_macro']:.3f}", "macro-F1")]
    common.render('<div class="side-specs">' + "".join(
        f"<div class='side-spec'><b>{v}</b><span>{k}</span></div>" for v, k in specs) + "</div>"
        f"<div class='side-foot'>Accuracy {meta['accuracy']:.3f} · mean of 5 stratified splits "
        "· CICIoT2023 flow features</div>")
    with st.popover("About this detector", icon=":material/info:", width="stretch"):
        st.markdown(
            "**What it does.** Scores one network flow at a time from 46 precomputed flow features "
            "and returns benign or an attack class (DDoS, DoS, Recon, Web, BruteForce, Spoofing, Mirai).\n\n"
            "**What to expect.** Trained on recorded CICIoT2023 lab traffic. Flood attacks (DDoS, DoS, "
            "Mirai) are caught about 99.8 % of the time; Web and brute-force attacks only about 58 %, "
            "and about 9 % of benign flows raise a false alarm.\n\n"
            "**Limits.**\n"
            "- Scores come from random splits of one dataset. One feature, **IAT**, acts almost like a "
            "capture identifier, so results on a new network are likely lower.\n"
            "- It does not capture packets and was not tested on gateway hardware.\n"
            "- Severity is a confidence band of the threat score, not an impact rating.\n\n"
            "Details: `docs/AUDIT.md` and `docs/WRITEUP.md`.")

page.run()
