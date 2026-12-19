"""Evaluator: detection metrics, per-split records and mean ± std aggregation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)

METRICS = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "fpr", "roc_auc"]


class Evaluator:
    """Computes the metrics reported for every (task, model, feature set, split).

    **False positive rate** is defined the same way for both tasks: the share of
    truly benign flows that the detector flags as any attack,
    ``FP / (FP + TN)`` with benign as the negative class (class index 0). That is
    the false-alarm rate an operator sees. For the 8-class task the macro
    one-vs-rest FPR over all classes is reported as well (``fpr_macro_ovr``).
    """

    def __init__(self, classes: list[str], benign_index: int = 0):
        self.classes = list(classes)
        self.benign_index = benign_index

    def evaluate(self, y_true, y_pred, y_score=None) -> dict:
        y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
        labels = np.arange(len(self.classes))
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels,
                                                     average="macro", zero_division=0)
        _, r_cls, _, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels,
                                                         average=None, zero_division=0)
        out = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision_macro": float(p),
            "recall_macro": float(r),
            "f1_macro": float(f),
            "fpr": self.benign_fpr(cm),
            "fpr_macro_ovr": self.macro_ovr_fpr(cm),
            "roc_auc": float("nan"),
            "confusion": cm,
        }
        for c, rc in zip(self.classes, r_cls):
            out[f"recall[{c}]"] = float(rc)
        if y_score is not None:
            out["roc_auc"] = self.auc(y_true, np.asarray(y_score))
        return out

    # ------------------------------------------------------------------ pieces
    def benign_fpr(self, cm: np.ndarray) -> float:
        b = self.benign_index
        negatives = cm[b].sum()
        return float((negatives - cm[b, b]) / negatives) if negatives else float("nan")

    @staticmethod
    def macro_ovr_fpr(cm: np.ndarray) -> float:
        total = cm.sum()
        fprs = []
        for i in range(cm.shape[0]):
            fp = cm[:, i].sum() - cm[i, i]
            tn = total - cm[i].sum() - cm[:, i].sum() + cm[i, i]
            if fp + tn:
                fprs.append(fp / (fp + tn))
        return float(np.mean(fprs))

    def auc(self, y_true: np.ndarray, y_score: np.ndarray) -> float:
        try:
            if len(self.classes) == 2:
                s = y_score[:, 1] if y_score.ndim == 2 else y_score
                return float(roc_auc_score(y_true, s))
            return float(roc_auc_score(y_true, y_score, multi_class="ovr", average="macro",
                                       labels=np.arange(len(self.classes))))
        except ValueError:
            return float("nan")

    def roc_curves(self, y_true, y_score, max_points: int = 300) -> dict[str, dict]:
        """ROC curve per class (one-vs-rest) or for 'Malicious' in the binary task,
        thinned to ``max_points`` points for storage and plotting."""
        y_true, y_score = np.asarray(y_true), np.asarray(y_score)
        targets = [1] if len(self.classes) == 2 else range(len(self.classes))
        curves = {}
        for i in targets:
            fpr, tpr, _ = roc_curve(y_true == i, y_score[:, i])
            if len(fpr) > max_points:
                keep = np.unique(np.linspace(0, len(fpr) - 1, max_points).astype(int))
                fpr, tpr = fpr[keep], tpr[keep]
            auc = float(roc_auc_score(y_true == i, y_score[:, i]))
            curves[self.classes[i]] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": auc}
        return curves

    # ------------------------------------------------------------------ aggregation
    @staticmethod
    def aggregate(runs: pd.DataFrame, by: list[str], cols: list[str] | None = None) -> pd.DataFrame:
        """Mean and standard deviation over splits (``<col>_mean`` / ``<col>_std``)."""
        cols = cols or [c for c in runs.columns
                        if c not in by and c != "seed" and pd.api.types.is_numeric_dtype(runs[c])]
        g = runs.groupby(by, sort=False)[cols]
        mean, std = g.mean(), g.std(ddof=1)
        out = pd.concat({"mean": mean, "std": std}, axis=1)
        out.columns = [f"{c}_{stat}" for stat, c in out.columns]
        out["n_splits"] = g.size()
        return out.reset_index()

    @staticmethod
    def fmt(mean: float, std: float, pct: bool = True, digits: int = 2) -> str:
        if pct:
            return f"{100 * mean:.{digits}f} ± {100 * std:.{digits}f}"
        return f"{mean:.{digits}f} ± {std:.{digits}f}"
