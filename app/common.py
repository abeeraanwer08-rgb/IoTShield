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

ROOT = Path(__file__).resolve().parent.parent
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


def verdict_block(verdict: str, attack_class: str) -> None:
    if verdict == C.BENIGN:
        st.success("**Benign** — no threat detected", icon=":material/verified_user:")
    else:
        st.error(f"**Malicious** — classified as **{attack_class}**", icon=":material/gpp_bad:")


def fmt_kb(kb: float) -> str:
    return f"{kb / 1024:,.1f} MB" if kb >= 1024 else f"{kb:,.1f} KB"
