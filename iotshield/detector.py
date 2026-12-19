"""Detector: load a saved pipeline bundle and score flow records."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from . import config as C
from .explain import (decision_path_rules, forest_contributions, occlusion_contributions)
from .models import set_n_jobs


class ValidationError(ValueError):
    """Raised when input records cannot be scored (e.g. required columns missing)."""


@dataclass
class Prediction:
    verdict: str                 # "Benign" or "Malicious"
    attack_class: str            # one of the 8 classes (or Benign/Malicious for binary models)
    threat_score: float          # probability that the flow is malicious
    confidence: float            # probability of the predicted class
    latency_ms: float
    probabilities: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ValidationReport:
    n_rows: int
    missing_required: list[str]
    missing_optional: list[str]
    extra_columns: list[str]
    non_numeric_cells: dict[str, int]
    rows_with_missing: int
    rows_with_inf: int

    @property
    def ok(self) -> bool:
        return not self.missing_required and self.n_rows > 0

    def messages(self) -> list[tuple[str, str]]:
        """(level, text) pairs for display."""
        out = []
        if self.n_rows == 0:
            out.append(("error", "The file has no data rows."))
        if self.missing_required:
            out.append(("error", "Missing columns the model needs: "
                        + ", ".join(self.missing_required)))
        if self.missing_optional:
            out.append(("info", f"{len(self.missing_optional)} of the 46 features are absent; "
                        "the model does not use them."))
        if self.non_numeric_cells:
            out.append(("warning", "Non-numeric values were treated as missing in: "
                        + ", ".join(f"{k} ({v})" for k, v in self.non_numeric_cells.items())))
        if self.rows_with_missing or self.rows_with_inf:
            out.append(("warning", f"{self.rows_with_missing} rows with missing and "
                        f"{self.rows_with_inf} with infinite values; those cells were "
                        "replaced by training medians."))
        if self.extra_columns:
            out.append(("info", f"Ignored {len(self.extra_columns)} extra column(s): "
                        + ", ".join(self.extra_columns[:8])
                        + (" …" if len(self.extra_columns) > 8 else "")))
        return out


class Detector:
    """Wraps a fitted ``FeatureSelector -> Preprocessor -> model`` pipeline.

    A bundle is a dict saved with joblib holding the pipeline and its metadata
    (task, class names, selected features, evaluation and profiling results).
    """

    def __init__(self, bundle: Mapping[str, Any]):
        self.bundle = dict(bundle)
        self.pipeline = self.bundle["pipeline"]
        set_n_jobs(self.pipeline, 1)
        self.classes: list[str] = list(self.bundle["classes"])
        self.task: str = self.bundle.get("task", "multiclass")
        self.name: str = self.bundle.get("name", "model")
        self.features: list[str] = list(self.bundle.get("features", C.FEATURES))
        sel = self.pipeline.named_steps["select"]
        self.selected: list[str] = list(sel.selected_names_)
        self.benign_index = self.classes.index(C.BENIGN)

    # ------------------------------------------------------------------ io
    @classmethod
    def load(cls, path: str | Path) -> "Detector":
        return cls(joblib.load(path))

    @staticmethod
    def save(bundle: Mapping[str, Any], path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(dict(bundle), path, compress=3)
        return path

    @property
    def model(self):
        return self.pipeline.named_steps["model"]

    @property
    def is_tree_model(self) -> bool:
        return isinstance(self.model, (DecisionTreeClassifier, RandomForestClassifier))

    # ------------------------------------------------------------------ input handling
    def validate(self, df: pd.DataFrame) -> tuple[np.ndarray, ValidationReport]:
        """Check a table of flow records and return the 46-column matrix the
        pipeline expects. Only the selected features are required; absent
        optional features are filled with NaN (the selector drops them)."""
        cols = list(df.columns)
        missing = [f for f in self.features if f not in cols]
        missing_required = [f for f in self.selected if f in missing]
        extra = [c for c in cols if c not in self.features]
        X = np.full((len(df), len(self.features)), np.nan)
        non_numeric: dict[str, int] = {}
        for j, f in enumerate(self.features):
            if f in cols:
                raw = df[f]
                num = pd.to_numeric(raw, errors="coerce")
                bad = int((num.isna() & raw.notna()).sum())
                if bad:
                    non_numeric[f] = bad
                X[:, j] = num.to_numpy(dtype=float)
        sel_idx = [self.features.index(f) for f in self.selected]
        Xs = X[:, sel_idx]
        report = ValidationReport(
            n_rows=len(df), missing_required=missing_required,
            missing_optional=[f for f in missing if f not in missing_required],
            extra_columns=extra, non_numeric_cells=non_numeric,
            rows_with_missing=int(np.isnan(Xs).any(axis=1).sum()) if len(df) else 0,
            rows_with_inf=int(np.isinf(Xs).any(axis=1).sum()) if len(df) else 0,
        )
        return X, report

    def _to_row(self, record) -> np.ndarray:
        if isinstance(record, np.ndarray):
            row = np.asarray(record, dtype=float).reshape(-1)
            if row.size != len(self.features):
                raise ValidationError(f"expected {len(self.features)} values, got {row.size}")
            return row
        if isinstance(record, pd.DataFrame):
            record = record.iloc[0]
        if isinstance(record, (pd.Series, Mapping)):
            rec = dict(record)
            missing = [f for f in self.selected if f not in rec]
            if missing:
                raise ValidationError("missing required features: " + ", ".join(missing))
            row = np.full(len(self.features), np.nan)
            for j, f in enumerate(self.features):
                if f in rec:
                    try:
                        row[j] = float(rec[f])
                    except (TypeError, ValueError):
                        row[j] = np.nan
            return row
        raise ValidationError(f"unsupported record type {type(record).__name__}")

    # ------------------------------------------------------------------ scoring
    def _threat(self, proba: np.ndarray) -> np.ndarray:
        return 1.0 - proba[:, self.benign_index]

    def predict_one(self, record) -> Prediction:
        row = self._to_row(record)[None, :]
        t0 = time.perf_counter_ns()
        proba = self.pipeline.predict_proba(row)
        latency = (time.perf_counter_ns() - t0) / 1e6
        p = proba[0]
        k = int(np.argmax(p))
        cls = self.classes[k]
        return Prediction(
            verdict=C.BENIGN if k == self.benign_index else "Malicious",
            attack_class=cls,
            threat_score=float(self._threat(proba)[0]),
            confidence=float(p[k]),
            latency_ms=latency,
            probabilities={c: float(v) for c, v in zip(self.classes, p)},
        )

    def predict_matrix(self, X: np.ndarray) -> tuple[pd.DataFrame, float]:
        """Score a validated 46-column matrix. Returns results and total ms."""
        t0 = time.perf_counter_ns()
        proba = self.pipeline.predict_proba(X)
        total_ms = (time.perf_counter_ns() - t0) / 1e6
        k = proba.argmax(axis=1)
        res = pd.DataFrame({
            "attack_class": np.array(self.classes, dtype=object)[k],
            "verdict": np.where(k == self.benign_index, C.BENIGN, "Malicious"),
            "threat_score": self._threat(proba),
            "confidence": proba[np.arange(len(k)), k],
        })
        return res, total_ms

    def predict(self, df: pd.DataFrame) -> tuple[pd.DataFrame, ValidationReport, float]:
        X, report = self.validate(df)
        if not report.ok:
            raise ValidationError("; ".join(m for lvl, m in report.messages() if lvl == "error"))
        res, total_ms = self.predict_matrix(X)
        return res, report, total_ms

    # ------------------------------------------------------------------ explanations
    def explain(self, record, tree_index: int = 0, top: int | None = None) -> dict:
        """Feature contributions for the predicted class and, for tree models,
        the decision path (of the tree, or of tree ``tree_index`` of a forest)."""
        row = self._to_row(record)
        sel = self.pipeline.named_steps["select"]
        prep = self.pipeline.named_steps["prep"]
        raw = sel.transform(row[None, :])[0]
        z = prep.transform(raw[None, :])[0]
        proba = self.model.predict_proba(z[None, :])[0]
        k = int(np.argmax(proba))

        if self.is_tree_model:
            bias, contrib = forest_contributions(self.model, z)
            method = "path decomposition"
        else:
            base = prep.transform(prep.medians_[None, :])[0]
            contrib = occlusion_contributions(self.model, z, base)
            bias = None
            method = "occlusion (feature set to training median)"

        table = pd.DataFrame({
            "feature": self.selected,
            "value": raw,
            "contribution": contrib[:, k],
            "towards_malicious": -contrib[:, self.benign_index],
        }).sort_values("contribution", key=np.abs, ascending=False, ignore_index=True)
        if top:
            table = table.head(top)

        out = {"predicted_class": self.classes[k], "probability": float(proba[k]),
               "method": method, "contributions": table,
               "bias": None if bias is None else float(bias[k]), "path": None}
        tree = None
        if isinstance(self.model, DecisionTreeClassifier):
            tree = self.model
        elif isinstance(self.model, RandomForestClassifier):
            tree = self.model.estimators_[tree_index % len(self.model.estimators_)]
        if tree is not None:
            out["path"] = decision_path_rules(tree, z, raw, self.selected,
                                              prep.inverse_value, self.classes)
        return out

    def global_importance(self) -> pd.DataFrame:
        """Impurity importance for tree models, otherwise the MI ranking."""
        sel = self.pipeline.named_steps["select"]
        if hasattr(self.model, "feature_importances_"):
            imp = self.model.feature_importances_
            kind = "impurity importance"
        else:
            imp = sel.scores_[sel.selected_] if sel.scores_.any() else np.zeros(len(self.selected))
            kind = "mutual information"
        return pd.DataFrame({"feature": self.selected, "importance": imp, "kind": kind}) \
            .sort_values("importance", ascending=False, ignore_index=True)
