"""Acceptance tests for research.models.forest.LongCutoffForest (task-21,
ADR-065).

Forest probabilities can change between sklearn versions, so none is written
here. The oracle is a plain RandomForestClassifier with the same settings and
seed, and results must be equal, not close.

LongCutoffForest is imported inside helpers and tests, never at the top, so a
missing module fails each test on its own instead of breaking collection.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier

from backtest.config import BacktestConfig
from backtest.engine import run_walk_forward

# -- Harness --------------------------------------------------------------------


def _model(**overrides):
    from research.models.forest import LongCutoffForest

    return LongCutoffForest(**{"n_estimators": 60, "min_samples_leaf": 5, **overrides})


def _data(n=300, seed=0, strength=1.0):
    """Features a, b, c and labels 1 / -1; only a carries any signal."""
    rng = np.random.default_rng(seed)
    index = pd.date_range("2026-01-01", periods=n, freq="D", tz="UTC")
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=["a", "b", "c"], index=index)
    up = strength * X["a"] + rng.normal(size=n) > 0
    return X, pd.Series(np.where(up, 1, -1), index=index)


def _weights(X):
    return pd.Series(np.linspace(0.1, 2, len(X)), index=X.index)


def _reference(X, up, sample_weight=None):
    """A plain forest with the ADR-065 settings, and its out-of-bag cutoff."""
    forest = RandomForestClassifier(
        n_estimators=60,
        criterion="entropy",
        max_features=None,
        min_samples_leaf=5,
        max_samples=0.35,
        class_weight="balanced_subsample",
        oob_score=True,
        random_state=0,
    )
    forest.fit(X, np.asarray(up).astype(int), sample_weight=sample_weight)
    return forest, np.quantile(forest.oob_decision_function_[:, 1], 0.75)


# -- Settings and cutoff --------------------------------------------------------


def test_default_settings_are_those_of_adr_065():
    from research.models.forest import LongCutoffForest

    model = LongCutoffForest()
    assert model.get_params() == {
        "n_estimators": 500,
        "min_samples_leaf": 25,
        "max_samples": 0.35,
        "cutoff": 0.75,
        "random_state": 0,
    }
    settings = model.fit(*_data()).forest_.get_params()
    expected = {
        "n_estimators": 500,
        "criterion": "entropy",
        "max_features": None,
        "min_samples_leaf": 25,
        "max_samples": 0.35,
        "bootstrap": True,
        "class_weight": "balanced_subsample",
        "oob_score": True,
        "random_state": 0,
        "max_depth": None,
        "n_jobs": None,
    }
    assert {name: settings[name] for name in expected} == expected


def test_goes_long_above_the_out_of_bag_cutoff():
    model = _model()
    X, y = _data()
    new, _ = _data(seed=1)
    forest, cutoff = _reference(X, y == 1)

    model.fit(X, y)
    assert isinstance(model.cutoff_, float)
    assert model.cutoff_ == cutoff
    sides = model.predict(new)
    assert np.issubdtype(sides.dtype, np.integer)
    np.testing.assert_array_equal(sides, forest.predict_proba(new)[:, 1] > cutoff)
    assert set(sides) == {0, 1}

    median = np.quantile(forest.oob_decision_function_[:, 1], 0.5)
    assert _model(cutoff=0.5).fit(X, y).cutoff_ == median


def test_a_probability_equal_to_the_cutoff_does_not_trade():
    X, y = _data()
    model = _model().fit(X, y)
    up = model.forest_.predict_proba(X)[:, 1]
    model.cutoff_ = float(up[3])
    sides = model.predict(X)
    assert sides[3] == 0
    assert (up > up[3]).any()
    assert (sides[up > up[3]] == 1).all()


def test_target_is_up_or_not_up():
    model = _model()
    X, y = _data()
    y.iloc[:40] = 0
    _, cutoff = _reference(X, y == 1)
    assert model.fit(X, y).cutoff_ == cutoff


def test_sample_weights_reach_the_forest():
    model = _model()
    X, y = _data()
    _, cutoff = _reference(X, y == 1, _weights(X))
    assert model.fit(X, y, sample_weight=_weights(X)).cutoff_ == cutoff
    assert _model().fit(X, y).cutoff_ != cutoff


def test_same_seed_repeats_and_clone_is_unfitted():
    X, y = _data()
    model = _model().fit(X, y)
    copy = clone(model)
    assert copy.get_params() == model.get_params()
    assert not hasattr(copy, "cutoff_")
    assert copy.fit(X, y).cutoff_ == model.cutoff_
    assert _model(random_state=1).fit(X, y).cutoff_ != model.cutoff_


# -- Behavior on new events -----------------------------------------------------


def test_trades_about_a_quarter_of_new_events():
    model = _model(n_estimators=200, min_samples_leaf=25)
    model.fit(*_data(1000, strength=0))
    new, _ = _data(2000, seed=1, strength=0)
    assert 0.15 < model.predict(new).mean() < 0.35


def test_picks_events_that_go_up_more_often():
    model = _model(min_samples_leaf=25).fit(*_data(1000))
    new, y = _data(1000, seed=1)
    went_up = (y == 1).to_numpy()
    chosen = model.predict(new) == 1
    assert went_up[chosen].mean() > 0.75
    assert went_up.mean() < 0.55


# -- Raises ---------------------------------------------------------------------


def test_missing_or_infinite_features_raise():
    X, y = _data()
    fitted = _model().fit(X, y)
    for value in (np.nan, np.inf):
        bad = X.copy()
        bad.iloc[7, 1] = value
        with pytest.raises(ValueError, match="missing or infinite"):
            _model().fit(bad, y)
        with pytest.raises(ValueError, match="missing or infinite"):
            fitted.predict(bad)


def test_target_without_both_classes_raises():
    model = _model()
    X, y = _data()
    # The last one is what passing returns instead of labels looks like.
    for target in (y * 0 + 1, y * 0 - 1, y * 0.01):
        with pytest.raises(ValueError, match="both"):
            model.fit(X, target)


@pytest.mark.filterwarnings("ignore:Some inputs do not have OOB scores")
def test_events_never_out_of_bag_raise():
    model = _model(n_estimators=1)
    with pytest.raises(ValueError, match="out of bag"):
        model.fit(*_data())


# -- Through the engine ---------------------------------------------------------


def test_engine_run_matches_fitting_by_hand():
    model = _model()
    X, y = _data()
    weights = _weights(X)
    event_returns = y * 0.05
    config = BacktestConfig(
        n_groups=4,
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
    result = run_walk_forward(
        model, X, y, event_returns, pd.Series(X.index, index=X.index), config,
        sample_weight=weights, register_trial=False,
    )

    sides = np.concatenate([
        _model()
        .fit(X.iloc[:start], y.iloc[:start], sample_weight=weights.iloc[:start])
        .predict(X.iloc[start:start + 100])
        for start in (100, 200)
    ])
    assert set(sides) == {0, 1}
    expected = sides * (event_returns.iloc[100:].to_numpy() - 0.013)
    np.testing.assert_allclose(
        result.paths[0].to_numpy(), expected, rtol=0, atol=1e-12
    )
