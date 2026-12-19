"""Preprocessor: robust numeric transform in front of every model."""

from __future__ import annotations

import numpy as np
from scipy.special import ndtri
from sklearn.base import BaseEstimator, TransformerMixin

METHODS = ("none", "log", "quantile")


def signed_log1p(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def signed_expm1(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.expm1(np.abs(x))


class Preprocessor(BaseEstimator, TransformerMixin):
    """Median imputation followed by one of three scalings, on NumPy arrays.

    * ``"none"``: imputation only. Trees split on raw values, so a monotone
      transform would change nothing but cost time; raw thresholds also keep the
      decision path readable.
    * ``"log"``: signed ``log1p`` then standardisation. CICIoT2023 features are
      heavy-tailed (``Rate`` and ``IAT`` span many orders of magnitude); this suits
      Gaussian Naive Bayes.
    * ``"quantile"``: map each feature through its ``n_quantiles`` training
      quantiles to a standard normal. Gives the MLP well-scaled inputs even for
      features whose informative differences are tiny relative to their range.
      Costs ``n_quantiles`` floats per feature.

    Missing or infinite values seen at inference time are replaced by training
    medians, so a malformed flow record never crashes the detector.
    """

    def __init__(self, method: str = "log", n_quantiles: int = 100):
        self.method = method
        self.n_quantiles = n_quantiles

    # ------------------------------------------------------------------ fit
    def fit(self, X, y=None):
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        X = np.asarray(X, dtype=np.float64)
        X = np.where(np.isfinite(X), X, np.nan)
        med = np.nanmedian(X, axis=0) if len(X) else np.zeros(X.shape[1])
        self.medians_ = np.where(np.isnan(med), 0.0, med)
        Z = self._impute(X)
        self.n_features_in_ = X.shape[1]
        self.mean_ = np.zeros(X.shape[1])
        self.scale_ = np.ones(X.shape[1])
        if self.method == "log":
            Z = signed_log1p(Z)
            self.mean_ = Z.mean(axis=0)
            std = Z.std(axis=0)
            self.scale_ = np.where(std > 1e-12, std, 1.0)
        elif self.method == "quantile":
            n_q = max(2, min(self.n_quantiles, len(Z)))
            self.references_ = np.linspace(0.0, 1.0, n_q)
            self.quantiles_ = np.quantile(Z, self.references_, axis=0)
            # keep quantiles strictly non-decreasing (float rounding)
            self.quantiles_ = np.maximum.accumulate(self.quantiles_, axis=0)
        return self

    def _impute(self, X: np.ndarray) -> np.ndarray:
        bad = ~np.isfinite(X)
        if bad.any():
            X = np.where(bad, self.medians_, X)
        return X

    # ------------------------------------------------------------------ transform
    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"expected {self.n_features_in_} features, got {X.shape[1]}")
        Z = self._impute(X)
        if self.method == "none":
            return Z
        if self.method == "log":
            return (signed_log1p(Z) - self.mean_) / self.scale_
        return self._quantile(Z)

    def _quantile(self, Z: np.ndarray) -> np.ndarray:
        out = np.empty_like(Z)
        r = self.references_
        for j in range(Z.shape[1]):
            q = self.quantiles_[:, j]
            # average of the forward and backward interpolation, so a value that
            # equals a run of tied quantiles (e.g. many zeros) maps to its middle
            out[:, j] = 0.5 * (np.interp(Z[:, j], q, r)
                               - np.interp(-Z[:, j], -q[::-1], -r[::-1]))
        eps = 1e-7
        return ndtri(np.clip(out, eps, 1 - eps))

    def inverse_value(self, j: int, z: float) -> float:
        """Map a value of transformed feature ``j`` back to raw units (used to show
        tree thresholds in the units of the original flow feature)."""
        if self.method == "none":
            return float(z)
        if self.method == "log":
            return float(signed_expm1(z * self.scale_[j] + self.mean_[j]))
        from scipy.special import ndtr
        return float(np.interp(ndtr(z), self.references_, self.quantiles_[:, j]))
