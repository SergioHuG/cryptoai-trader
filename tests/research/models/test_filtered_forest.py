"""Acceptance tests for research.models.filtered.FilteredForest (task-26,
ADR-068).

The oracle is a second method: two plain RandomForestClassifiers with ADR-065's
settings. All events are made up, and the signal in feature ``a`` only works
while ``c`` is positive, which the first model never sees.

The module is imported inside a helper, never at the top, so a missing module
fails each test on its own instead of breaking collection.
"""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier

from backtest.config import BacktestConfig
from backtest.engine import run_cpcv
from research.models.forest import LongCutoffForest

BASE = ["a", "b"]


# -- Harness --------------------------------------------------------------------


def _filtered(**settings):
    from research.models.filtered import FilteredForest

    return FilteredForest(BASE, **settings)


def _events(n=1200, seed=0):
    """Features, labels 1 / -1, weights and the true signal."""
    rng = np.random.default_rng(seed)
    index = pd.date_range("2026-01-01", periods=n, freq="D", tz="UTC")
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"), index=index)
    signal = X["a"] * (X["c"] > 0)
    up = signal + rng.normal(0, 0.7, n) > 0
    y = pd.Series(np.where(up, 1, -1), index=index)
    weight = pd.Series(rng.uniform(0.2, 2, n), index=index)
    return X, y, weight, signal


def _by_hand(X, y, weight, cutoff):
    """A plain forest, its out-of-bag up-probabilities and their quantile."""
    forest = RandomForestClassifier(
        n_estimators=100,
        criterion="entropy",
        max_features=None,
        min_samples_leaf=25,
        max_samples=0.35,
        class_weight="balanced_subsample",
        oob_score=True,
        random_state=0,
    )
    forest.fit(X, (y == 1).astype(int), sample_weight=weight)
    out_of_bag = forest.oob_decision_function_[:, 1]
    return forest, out_of_bag, np.quantile(out_of_bag, cutoff)


# -- Settings -------------------------------------------------------------------


def test_settings_are_the_approved_ones():
    params = _filtered().get_params()
    shared = {
        "n_estimators": 500, "min_samples_leaf": 25, "max_samples": 0.35,
        "cutoff": 0.75, "random_state": 0,
    }
    assert params == {"base_features": BASE, "filter_cutoff": 0.5, **shared}
    assert LongCutoffForest().get_params() == shared
    # strategy_id stores the settings as JSON.
    assert json.loads(json.dumps(params)) == params
    assert clone(_filtered()).get_params() == params


# -- Against a second method ----------------------------------------------------


def test_matches_two_forests_built_by_hand():
    X, y, weight, _ = _events()
    train, new = X.iloc[:901], X.iloc[901:]
    target = y.iloc[:901]
    for weights in (weight.iloc[:901], None):
        first, out_of_bag, cutoff = _by_hand(train[BASE], target, weights, 0.75)
        picked = out_of_bag > cutoff
        assert (out_of_bag == cutoff).sum() == 1  # on the cutoff, so not picked
        second, _, filter_cutoff = _by_hand(
            train[picked], target[picked],
            None if weights is None else weights[picked], 0.5,
        )

        model = _filtered(n_estimators=100)
        assert model.fit(train, target, sample_weight=weights) is model
        assert isinstance(model.first_, LongCutoffForest)
        chance = second.predict_proba(new)[:, 1]
        np.testing.assert_allclose(
            model.second_.forest_.predict_proba(new)[:, 1], chance, rtol=0, atol=1e-12
        )
        trades = (first.predict_proba(new[BASE])[:, 1] > cutoff) & (
            chance > filter_cutoff
        )
        got = model.predict(new)
        assert np.issubdtype(got.dtype, np.integer)
        assert got.tolist() == trades.astype(int).tolist()
        assert set(got) == {0, 1}


# -- What the filter does -------------------------------------------------------


def test_trades_are_some_of_the_first_models_trades():
    X, y, weight, _ = _events()
    train, new = X.iloc[:900], X.iloc[900:]
    data = y.iloc[:900], weight.iloc[:900]
    both = _filtered(n_estimators=100).fit(train, *data).predict(new)
    alone = LongCutoffForest(n_estimators=100).fit(train[BASE], *data)
    first = alone.predict(new[BASE])
    assert (first[both == 1] == 1).all()
    assert 0.2 < both.sum() / first.sum() < 0.8


def test_filter_helps_when_the_signal_depends_on_a_new_feature():
    X, y, weight, signal = _events(n=2000, seed=1)
    train, new, rest = X.iloc[:1500], X.iloc[1500:], signal.iloc[1500:].to_numpy()
    model = _filtered().fit(train, y.iloc[:1500], weight.iloc[:1500])
    first = rest[model.first_.predict(new[BASE]) == 1].mean()
    assert first > 0
    assert rest[model.predict(new) == 1].mean() > 1.3 * first


def test_too_few_picks_to_split_never_trades():
    X, y, weight, _ = _events()
    model = _filtered().fit(X.iloc[:400], y.iloc[:400], weight.iloc[:400])
    new = X.iloc[400:]
    assert model.first_.predict(new[BASE]).sum() > 0
    assert model.predict(new).sum() == 0


# -- Raises that pass through ---------------------------------------------------


def test_missing_values_raise_in_every_feature():
    X, y, weight, _ = _events()
    model = _filtered(n_estimators=100).fit(X, y, weight)
    for column in ("a", "d"):
        bad = X.copy()
        bad.loc[bad.index[7], column] = np.nan
        with pytest.raises(ValueError, match="missing"):
            model.predict(bad)
    with pytest.raises(ValueError, match="missing"):
        _filtered(n_estimators=100).fit(X.assign(a=np.nan), y, weight)


# -- Through the engine ---------------------------------------------------------


def test_runs_through_the_engine():
    X, y, weight, _ = _events(n=300)
    config = BacktestConfig(
        n_groups=6,
        n_test_groups=2,
        n_wf_splits=2,
        embargo_pct=0.0,
        n_sims=1,
        seed=0,
        burn_in=0,
        pbo_partitions=2,
        psr_benchmark=0.0,
        gate_threshold=0.95,
        pbo_threshold=0.5,
        round_trip_cost=0.013,
        allow_short=False,
    )
    result = run_cpcv(
        _filtered(n_estimators=40, min_samples_leaf=5),
        X, y, 0.05 * y, pd.Series(X.index, index=X.index), config,
        sample_weight=weight, register_trial=False,
    )
    paths = result.paths.to_numpy()
    traded = paths != 0
    assert 0.03 < traded.mean() < 0.30
    net = np.broadcast_to((0.05 * y - 0.013).to_numpy()[:, None], paths.shape)
    np.testing.assert_allclose(paths[traded], net[traded], rtol=0, atol=1e-12)
