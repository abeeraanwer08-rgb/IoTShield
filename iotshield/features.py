"""FeatureSelector: keep the top-k features ranked by mutual information."""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import mutual_info_classif

from . import config as C
from .preprocessing import signed_log1p


class FeatureSelector(BaseEstimator, TransformerMixin):
    """Rank features by mutual information with the target and keep the top ``k``.

    ``k=None`` keeps every feature (the "all features" baseline). Features named
    in ``exclude`` are never selected (used for the "without IAT" ablation), so
    every pipeline still takes the full 46-column record as input.

    MI is estimated on ``mi_sample`` training rows drawn uniformly at random, after
    a signed log transform. That is far cheaper than using every row and is stable
    for the leading features (``results/mi_scores.csv`` shows the spread across
    splits). Scores can also be passed in (``scores``) so that one ranking per
    split is shared by all models.
    """

    def __init__(self, k: int | None = None, feature_names: list[str] | None = None,
                 scores: np.ndarray | None = None, exclude: list[str] | None = None,
                 mi_sample: int = C.MI_SAMPLE, random_state: int = 0):
        self.k = k
        self.feature_names = feature_names
        self.scores = scores
        self.exclude = exclude
        self.mi_sample = mi_sample
        self.random_state = random_state

    @staticmethod
    def compute_scores(X, y, mi_sample: int = C.MI_SAMPLE, random_state: int = 0) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        rng = np.random.default_rng(random_state)
        if mi_sample and len(X) > mi_sample:
            idx = rng.choice(len(X), size=mi_sample, replace=False)
            X, y = X[idx], y[idx]
        Z = signed_log1p(np.where(np.isfinite(X), X, 0.0))
        # Features with few distinct values (flags, protocol indicators) are
        # treated as discrete, the rest as continuous.
        discrete = np.array([len(np.unique(Z[:, j])) <= 20 for j in range(Z.shape[1])])
        # sklearn warns that MI is a "clustering metric" on continuous input; the
        # kNN estimator used here is the intended one, so silence that warning.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return mutual_info_classif(Z, y, discrete_features=discrete,
                                       random_state=random_state, n_neighbors=3)

    def fit(self, X, y=None):
        X = np.asarray(X)
        n = X.shape[1]
        names = list(self.feature_names) if self.feature_names is not None else \
            (list(C.FEATURES) if n == len(C.FEATURES) else [f"f{i}" for i in range(n)])
        if self.scores is not None:
            scores = np.asarray(self.scores, dtype=float)
        elif self.k is None:
            scores = np.zeros(n)
        else:
            scores = self.compute_scores(X, y, self.mi_sample, self.random_state)
        excluded = set(self.exclude or [])
        order = [i for i in np.argsort(-scores, kind="stable") if names[i] not in excluded]
        if self.k is None:
            self.selected_ = np.array(sorted(order), dtype=int)
        else:
            self.selected_ = np.array(order[: min(int(self.k), len(order))], dtype=int)
        self.scores_ = scores
        self.feature_names_in_ = np.array(names, dtype=object)
        self.selected_names_ = [names[i] for i in self.selected_]
        self.n_features_in_ = n
        return self

    def transform(self, X):
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return X[:, self.selected_]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.selected_names_, dtype=object)
