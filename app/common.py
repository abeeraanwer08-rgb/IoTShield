"""Shared state, cached resources and chart helpers for the Streamlit app."""

from __future__ import annotations

import base64
import html
import json
import os
import re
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
# Navy / white enterprise palette. Red = malicious, green = benign, everywhere.
NAVY, NAVY_DK, NAVY_MID, BLUE = "#14306B", "#0A1B3D", "#1E4A9A", "#2F5BB7"
MODEL_COLORS = {     # categorical order for the model-comparison scatter (fixed per model)
    "DecisionTree-pruned": "#257de0",
    "RandomForest-small": "#f47230",
    "MLP": "#00b894",
    "RandomForest": "#f2a600",
    "DecisionTree": "#ee7fac",
    "GaussianNB": "#008a17",
}
MODEL_ORDER = list(MODEL_COLORS)
SERIES = "#1E3F8F"                         # single-series marks (navy)
SOFT = "#C9D6EE"                           # de-emphasised bars
POSITIVE, NEGATIVE = "#1E3F8F", "#E0A100"  # raises / lowers (explanations)
GOOD, CRITICAL = "#12A150", "#D92D3A"      # benign / malicious (always with icon + label)
GRID, AXIS, INK, INK2 = "#E6EBF4", "#C3CDE0", "#0F1E3D", "#5B6B88"
FEATURE_SET_ORDER = ["all", "top20", "top15", "top10"]
# Threat severity = a band of the model's threat score (1 - P(Benign)). It is a confidence band,
# not an impact assessment: the model does not know what the device is worth.
SEVERITY = [   # (minimum score, name, text colour, background)
    (0.90, "Critical", "#8F0F22", "#F9DEE2"),
    (0.70, "High", "#E03A45", "#FDECEE"),
    (0.50, "Medium", "#C46A12", "#FDF0E1"),
    (0.20, "Low", "#3F63AD", "#E8EEFA"),
    (0.00, "Clear", "#0E8A44", "#E7F6EC"),
]
SEVERITY_ORDER = [name for _, name, _, _ in SEVERITY]
SEVERITY_COLORS = {name: fg for _, name, fg, _ in SEVERITY}
SEVERITY_BG = {name: bg for _, name, _, bg in SEVERITY}


def severity(score: float) -> str:
    for lo, name, _, _ in SEVERITY:
        if score >= lo:
            return name
    return "Clear"


def severity_of(scores) -> pd.Series:
    """Vectorised ``severity`` for a Series / array of threat scores."""
    return pd.Series(scores).map(severity)


def severity_scale() -> alt.Scale:
    return alt.Scale(domain=SEVERITY_ORDER, range=[SEVERITY_COLORS[n] for n in SEVERITY_ORDER])


def sev_badge(name: str) -> str:
    return (f'<span class="sev" style="color:{SEVERITY_COLORS[name]};background:{SEVERITY_BG[name]};'
            f'border-color:{SEVERITY_COLORS[name]}55">{name.upper()}</span>')


FONT = "Segoe UI, Inter, -apple-system, Helvetica Neue, Arial, sans-serif"


def style(chart: alt.Chart) -> alt.Chart:
    """Recessive axes, hairline grid, enterprise typography."""
    return (chart.configure_axis(gridColor=GRID, domainColor=AXIS, tickColor=AXIS,
                                 labelColor=INK2, titleColor=INK2, labelFontSize=12,
                                 titleFontSize=12, titleFontWeight="normal", labelFont=FONT,
                                 titleFont=FONT, titlePadding=10, labelOverlap=False)
            .configure_legend(labelColor=INK2, titleColor=INK2, labelFontSize=12,
                              titleFontSize=12, titleFontWeight="normal", labelFont=FONT,
                              titleFont=FONT, symbolSize=110)
            .configure_text(font=FONT)
            .configure_view(strokeWidth=0)
            .configure(background="#FFFFFF"))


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
def audit() -> dict | None:
    """results/audit.json written by scripts/audit.py (None if the audit has not been run)."""
    path = C.RESULTS_DIR / "audit.json"
    return json.loads(path.read_text()) if path.exists() else None


@st.cache_data
def audit_csv(name: str) -> pd.DataFrame | None:
    path = C.RESULTS_DIR / name
    return pd.read_csv(path) if path.exists() else None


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
    st.session_state["record_orig"] = dict(st.session_state["record"])
    st.session_state["record_row"] = int(row.name) + 1 if isinstance(row.name, (int, np.integer)) else None
    st.session_state["record_truth"] = row.get(C.GROUP_COL) if hasattr(row, "get") else None
    st.session_state["record_label"] = row.get(C.LABEL_COL) if hasattr(row, "get") else None
    st.session_state["record_source"] = source


def ensure_record() -> None:
    if "record" not in st.session_state:
        set_record(pick_row("benign", np.random.default_rng(0)), "held-out benign flow")




# --------------------------------------------------------------------------- UI kit
_ICONS = {
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>',
    "shield-alert": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="M12 8v4"/><path d="M12 16h.01"/>',
    "shield-check": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/>',
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>',
    "zap": '<path d="M13 2 3 14h9l-1 8 10-12h-9l1-8z"/>',
    "percent": '<path d="M19 5 5 19"/><circle cx="6.5" cy="6.5" r="2.5"/><circle cx="17.5" cy="17.5" r="2.5"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/>',
    "check": '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><path d="m9 11 3 3L22 4"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "file": '<path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"/><path d="M14 2v6h6"/>',
    "cpu": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M15 2v2M15 20v2M2 15h2M2 9h2M20 15h2M20 9h2M9 2v2M9 20v2"/>',
    "layers": '<path d="m12 2 10 5-10 5L2 7l10-5z"/><path d="m2 17 10 5 10-5"/><path d="m2 12 10 5 10-5"/>',
    "box": '<path d="M21 8 12 3 3 8v8l9 5 9-5V8z"/><path d="m3 8 9 5 9-5M12 13v8"/>',
    "trend": '<path d="m22 7-8.5 8.5-5-5L2 17"/><path d="M16 7h6v6"/>',
    "bars": '<path d="M3 3v18h18"/><path d="M18 17V9M13 17V5M8 17v-3"/>',
    "award": '<circle cx="12" cy="8" r="6"/><path d="M15.5 13.5 17 22l-5-3-5 3 1.5-8.5"/>',
    "list": '<path d="M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01"/>',
    "gauge": '<path d="m12 14 4-4"/><path d="M3.34 19a10 10 0 1 1 17.32 0"/>',
}
TONES = {"navy": ("#E8EEFA", NAVY), "red": ("#FDECEE", CRITICAL), "green": ("#E7F6EC", GOOD),
         "amber": ("#FFF4D6", "#B07A00")}


def icon(name: str, size: int = 22) -> str:
    """Icon as a CSS mask, so it takes the text colour and survives HTML sanitising."""
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#000" '
           f'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">{_ICONS[name]}</svg>')
    uri = base64.b64encode(svg.encode()).decode()
    return (f'<span class="ic" style="--i:url(data:image/svg+xml;base64,{uri});'
            f'width:{size}px;height:{size}px"></span>')


def md_inline(text: str) -> str:
    """Escape text, then allow **bold** and `code`."""
    t = html.escape(text, quote=False)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![\w*])\*([^*\n]+?)\*(?![\w*])", r"<i>\1</i>", t)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", t)


def render(markup: str) -> None:
    st.html(markup)


def card(name: str):
    """A white bordered card (styled in CSS through its key)."""
    return st.container(border=True, key=f"card-{name}")


def card_title(title: str, sub: str | None = None, ico: str | None = None) -> None:
    left = f'<span class="ct-ico">{icon(ico, 18)}</span>' if ico else ""
    s = f'<div class="ct-sub">{md_inline(sub)}</div>' if sub else ""
    render(f'<div class="ct">{left}<div><div class="ct-t">{html.escape(title)}</div>{s}</div></div>')


def kpi_cards(items: list[dict]) -> None:
    """items: label, value, icon, tone (navy|red|green|amber), sub, help."""
    cells = []
    for it in items:
        bg, fg = TONES[it.get("tone", "navy")]
        sub = f'<div class="kpi-sub">{md_inline(it["sub"])}</div>' if it.get("sub") else ""
        tip = f' title="{html.escape(it["help"], quote=True)}"' if it.get("help") else ""
        cells.append(
            f'<div class="kpi kpi-{it.get("tone", "navy")}"{tip}>'
            f'<div class="kpi-top"><div class="kpi-label">{html.escape(it["label"])}</div>'
            f'<div class="kpi-ico" style="background:{bg};color:{fg}">{icon(it.get("icon", "activity"), 20)}</div></div>'
            f'<div class="kpi-value">{html.escape(str(it["value"]))}</div>{sub}</div>')
    render(f'<div class="kpi-grid" style="--n:{len(items)}">{"".join(cells)}</div>')


def _model_chip() -> str:
    try:
        meta = next(m for m in registry()["models"] if m["file"] == current_file())
        return (f'<span class="pill pill-navy">{icon("cpu", 14)}{html.escape(meta["name"])}'
                f'<i>{fmt_kb(meta["size_kb"])} · {meta["latency_ms"]:.2f} ms</i></span>')
    except Exception:  # noqa: BLE001 - the header must never break a page
        return ""


def page_header(title: str, subtitle: str, ico: str = "shield") -> None:
    render(f'<div class="ph"><div class="ph-ico">{icon(ico, 26)}</div>'
           f'<div class="ph-text"><div class="ph-eyebrow">IoTShield · Intrusion detection</div>'
           f'<h1>{html.escape(title)}</h1><p>{md_inline(subtitle)}</p></div>'
           f'<div class="ph-right">{_model_chip()}</div></div>')


def verdict_block(verdict: str, attack_class: str, threat: float | None = None) -> None:
    if verdict == C.BENIGN:
        tone, ico, head, sub = "ok", "shield-check", "Benign traffic", "No threat detected"
    else:
        tone, ico, head, sub = "bad", "shield-alert", f"Malicious: {attack_class}", "Alert raised"
    chips = ""
    if threat is not None:
        chips = (f'<div class="v-chips">{sev_badge(severity(threat))}'
                 f'<span class="vpill">Threat score {threat:.2f}</span></div>')
    render(f'<div class="verdict {tone}"><div class="v-ico">{icon(ico, 30)}</div>'
           f'<div class="v-text"><div class="v-t">{html.escape(head)}</div>'
           f'<div class="v-s">{sub}</div></div>{chips}</div>')


def notice(text: str, tone: str = "navy", ico: str = "shield") -> None:
    """A calm call-out box (tone: navy | amber | red | green)."""
    render(f'<div class="notice notice-{tone}"><div class="n-ico">{icon(ico, 20)}</div>'
           f'<div class="n-text">{md_inline(text)}</div></div>')


def stepper(steps: list[str], active: int) -> None:
    """Numbered progress header; steps before ``active`` are done."""
    cells = []
    for i, name in enumerate(steps):
        state = "done" if i < active else ("on" if i == active else "")
        mark = "✓" if i < active else str(i + 1)
        cells.append(f'<div class="stp {state}"><span class="stp-n">{mark}</span>'
                     f'<span class="stp-t">{html.escape(name)}</span></div>')
    render(f'<div class="stepper">{"".join(cells)}</div>')


def detail_grid(items: list[tuple[str, str]]) -> None:
    """Label / value cells for one record (values are trusted HTML, escape them first)."""
    cells = "".join(f'<div class="dg-c"><div class="dg-l">{html.escape(k)}</div>'
                    f'<div class="dg-v">{v}</div></div>' for k, v in items)
    render(f'<div class="dgrid">{cells}</div>')


def html_table(rows: list[tuple], headers: list[str], widths: list[str] | None = None) -> None:
    """Readable wrapping table (st.dataframe truncates long text)."""
    w = widths or [""] * len(headers)
    head = "".join(f'<th style="width:{x}">{html.escape(h)}</th>' for h, x in zip(headers, w))
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    render(f'<table class="tbl"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>')


def badge(text: str, tone: str = "navy") -> str:
    return f'<span class="pill pill-{tone}">{html.escape(text)}</span>'


def fmt_kb(kb: float) -> str:
    return f"{kb / 1024:,.1f} MB" if kb >= 1024 else f"{kb:,.1f} KB"


def inject_css() -> None:
    st.markdown("<style>" + (Path(__file__).parent / "assets" / "theme.css").read_text() + "</style>",
                unsafe_allow_html=True)
