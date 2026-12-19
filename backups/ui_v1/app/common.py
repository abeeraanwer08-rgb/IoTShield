"""Shared state, cached resources and chart helpers for the Streamlit app."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[3]   # repo root (this copy lives in backups/ui_v1/app)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from iotshield import Detector, Logger  # noqa: E402
from iotshield import config as C  # noqa: E402

# --------------------------------------------------------------------------- palette
# Validated categorical order (fixed per model, never re-assigned by rank).
MODEL_COLORS = {
    "DecisionTree-pruned": "#257de0",
    "RandomForest-small": "#f47230",
    "MLP": "#00b894",
    "RandomForest": "#f2a600",
    "DecisionTree": "#ee7fac",
    "GaussianNB": "#008a17",
}
MODEL_ORDER = list(MODEL_COLORS)
SERIES = "#257de0"            # single-series marks
POSITIVE, NEGATIVE = "#257de0", "#ec4647"   # diverging pair
GOOD, CRITICAL = "#0aac23", "#dc3c3d"       # status (always with icon + label)
GRID, AXIS, INK2 = "#e7e7e7", "#c2c2c2", "#666666"
FEATURE_SET_ORDER = ["all", "top20", "top15", "top10"]


def style(chart: alt.Chart) -> alt.Chart:
    """Recessive axes and hairline grid."""
    return (chart.configure_axis(gridColor=GRID, domainColor=AXIS, tickColor=AXIS,
                                 labelColor=INK2, titleColor=INK2, labelFontSize=12,
                                 titleFontSize=12, titleFontWeight="normal")
            .configure_legend(labelColor=INK2, titleColor=INK2, labelFontSize=12,
                              titleFontSize=12, titleFontWeight="normal")
            .configure_view(strokeWidth=0))


# --------------------------------------------------------------------------- resources
@st.cache_data
def registry() -> dict:
    return json.loads(C.REGISTRY_PATH.read_text())


@st.cache_resource
def load_detector(file: str) -> Detector:
    return Detector.load(C.MODELS_DIR / file)


@st.cache_resource
def _logger(path: str) -> Logger:
    return Logger(path)


def get_logger() -> Logger:
    """History database; IOTSHIELD_DB overrides the default logs/predictions.db."""
    return _logger(os.environ.get("IOTSHIELD_DB", str(C.LOG_DB)))


@st.cache_data
def holdout() -> pd.DataFrame:
    return pd.read_csv(C.HOLDOUT_PATH)


@st.cache_data
def summary() -> pd.DataFrame:
    return pd.read_csv(C.RESULTS_DIR / "summary.csv")


@st.cache_data
def confusions() -> dict:
    return json.loads((C.RESULTS_DIR / "confusion.json").read_text())


def current_file() -> str:
    return st.session_state.get("model_file") or registry()["default"]


def detector() -> Detector:
    return load_detector(current_file())


def model_label(det: Detector) -> str:
    return f"{det.name} · {det.bundle.get('feature_set', '')}"


# --------------------------------------------------------------------------- samples
def pick_row(kind: str, rng: np.random.Generator | None = None) -> pd.Series:
    """A held-out flow: kind = 'benign', 'malicious' or 'any'."""
    hold = holdout()
    rng = rng or np.random.default_rng()
    if kind == "benign":
        pool = hold[hold[C.GROUP_COL] == C.BENIGN]
    elif kind == "malicious":
        pool = hold[hold[C.GROUP_COL] != C.BENIGN]
    else:
        pool = hold
    return pool.iloc[int(rng.integers(len(pool)))]


def set_record(row: pd.Series, source: str) -> None:
    st.session_state["record"] = {f: float(row[f]) for f in C.FEATURES}
    st.session_state["record_truth"] = row.get(C.GROUP_COL) if hasattr(row, "get") else None
    st.session_state["record_label"] = row.get(C.LABEL_COL) if hasattr(row, "get") else None
    st.session_state["record_source"] = source


def ensure_record() -> None:
    if "record" not in st.session_state:
        set_record(pick_row("benign", np.random.default_rng(0)), "held-out benign flow")


CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 1300px;}
[data-testid="stSidebar"] {background: #0f1b33;}
[data-testid="stSidebar"] * {color: #e8eefb !important;}
[data-testid="stSidebar"] [data-testid="stSelectbox"] .react-aria-ComboBox > div {background: #1c2b4d !important; border: 1px solid #3a4f7d !important; border-radius: 8px;}
[data-testid="stSidebar"] [data-testid="stSelectbox"] input {color: #ffffff !important; -webkit-text-fill-color: #ffffff !important; opacity: 1 !important;}
[data-testid="stMetric"] {background: #f3f6fb; border-radius: 12px; padding: 4px 8px;}
h1 {font-weight: 750; letter-spacing: -0.01em;}
.hero {background: linear-gradient(120deg,#0f1b33 0%,#1b3a73 60%,#257de0 100%);
  color: #fff; border-radius: 16px; padding: 26px 30px; margin-bottom: 18px;}
.hero h2 {margin: 0 0 4px 0; font-size: 1.7rem; color: #fff;}
.hero p {margin: 0 0 14px 0; color: #cfe0fb; font-size: 1.0rem;}
.chips {display: flex; gap: 10px; flex-wrap: wrap;}
.chip {background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.25);
  border-radius: 999px; padding: 6px 14px; font-size: .92rem; color: #fff;}
.chip b {font-size: 1.05rem;}
.verdict {border-radius: 14px; padding: 18px 22px; margin: 6px 0 14px 0; display: flex;
  align-items: center; gap: 16px;}
.verdict .ico {font-size: 2.2rem; line-height: 1;}
.verdict .t {font-size: 1.35rem; font-weight: 750; margin: 0;}
.verdict .s {margin: 2px 0 0 0; font-size: .95rem; opacity: .85;}
.verdict.ok {background: #e8f7ec; border: 1px solid #9bd8aa; color: #0b5a1c;}
.verdict.bad {background: #fdecec; border: 1px solid #f1a9aa; color: #8f1d1e;}
.step {border-left: 4px solid #257de0; background: #f3f6fb; padding: 8px 14px;
  border-radius: 0 10px 10px 0; margin: 6px 0; font-size: .95rem;}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str, chips: list[tuple[str, str]]) -> None:
    html = "".join(f"<span class='chip'><b>{v}</b> {k}</span>" for k, v in chips)
    st.markdown(f"<div class='hero'><h2>{title}</h2><p>{subtitle}</p>"
                f"<div class='chips'>{html}</div></div>", unsafe_allow_html=True)


def verdict_block(verdict: str, attack_class: str, threat: float | None = None) -> None:
    extra = "" if threat is None else f" · threat score {threat:.2f}"
    if verdict == C.BENIGN:
        st.markdown("<div class='verdict ok'><div class='ico'>🛡️</div><div>"
                    "<p class='t'>Benign traffic</p>"
                    f"<p class='s'>No threat detected{extra}</p></div></div>",
                    unsafe_allow_html=True)
    else:
        st.markdown("<div class='verdict bad'><div class='ico'>🚨</div><div>"
                    f"<p class='t'>Malicious: {attack_class}</p>"
                    f"<p class='s'>Alert raised{extra}</p></div></div>",
                    unsafe_allow_html=True)


def fmt_kb(kb: float) -> str:
    return f"{kb / 1024:,.1f} MB" if kb >= 1024 else f"{kb:,.1f} KB"
