import numpy as np
import pytest

from iotshield import config as C
from iotshield.features import FeatureSelector
from iotshield.preprocessing import Preprocessor


@pytest.mark.parametrize("method", ["none", "log", "quantile"])
def test_preprocessor_imputes_and_stays_finite(method, xy):
    X, _, _ = xy
    prep = Preprocessor(method=method).fit(X)
    bad = X[:3].copy()
    bad[0, 0], bad[1, 1], bad[2, 2] = np.nan, np.inf, -np.inf
    Z = prep.transform(bad)
    assert Z.shape == (3, X.shape[1]) and np.isfinite(Z).all()
    # a 1-D row is accepted as a single record
    assert prep.transform(X[0]).shape == (1, X.shape[1])


def test_preprocessor_rejects_wrong_width(xy):
    X, _, _ = xy
    prep = Preprocessor().fit(X)
    with pytest.raises(ValueError):
        prep.transform(X[:, :5])
    with pytest.raises(ValueError):
        Preprocessor(method="minmax").fit(X)


def test_log_scaling_is_standardised(xy):
    X, _, _ = xy
    Z = Preprocessor(method="log").fit(X).transform(X)
    assert np.allclose(Z.mean(axis=0), 0, atol=1e-8)
    nonconst = X.std(axis=0) > 0
    assert np.allclose(Z.std(axis=0)[nonconst], 1, atol=1e-6)


def test_quantile_is_monotone_and_roughly_normal(xy):
    X, _, _ = xy
    prep = Preprocessor(method="quantile").fit(X)
    col = np.sort(X[:, 4])
    Z = prep.transform(np.tile(col[:, None], (1, X.shape[1])))[:, 4]
    assert np.all(np.diff(Z) >= -1e-12)
    assert abs(np.median(prep.transform(X)[:, 4])) < 0.2


@pytest.mark.parametrize("method", ["none", "log"])
def test_inverse_value_round_trips(method, xy):
    X, _, _ = xy
    prep = Preprocessor(method=method).fit(X)
    raw = X[7, 4]
    z = prep.transform(X[7:8])[0, 4]
    assert prep.inverse_value(4, z) == pytest.approx(raw, rel=1e-9)


def test_selector_ranks_informative_features_first(xy):
    X, y, _ = xy
    sel = FeatureSelector(k=3, mi_sample=0).fit(X, y)
    assert {"flow_duration", "Rate"} <= set(sel.selected_names_)
    assert sel.transform(X).shape == (len(X), 3)
    assert list(sel.get_feature_names_out()) == sel.selected_names_


def test_selector_all_features_keeps_original_order(xy):
    X, y, _ = xy
    sel = FeatureSelector(k=None).fit(X, y)
    assert sel.selected_names_ == C.FEATURES


def test_selector_exclude_and_precomputed_scores(xy):
    X, y, _ = xy
    scores = np.arange(46, dtype=float)       # last feature (Weight) ranks first
    sel = FeatureSelector(k=2, scores=scores, exclude=["Weight"]).fit(X, y)
    assert sel.selected_names_ == ["Variance", "Covariance"]
    sel_all = FeatureSelector(k=None, exclude=["IAT"]).fit(X, y)
    assert "IAT" not in sel_all.selected_names_ and len(sel_all.selected_) == 45
