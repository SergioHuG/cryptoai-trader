"""FilteredForest -- the strategy 4 model: one forest finds trades, a second one
decides which of them to take (ADR-068).

The backtest engine calls ``fit`` and ``predict`` and nothing else (ADR-031), so
both models live in one estimator.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from research.models.forest import LongCutoffForest

__all__ = ["FilteredForest"]


class FilteredForest(BaseEstimator):
    """Two :class:`~research.models.forest.LongCutoffForest` in a row: go long
    only where both say so.

    The first sees the base strategy's features. The second sees every feature,
    and learns only from the training events the first one would have picked.

    ADR-065 and ADR-068 fix the settings. They are not to be tuned: a change is a
    new trial (ADR-063).

    The second model learns from only about a quarter of the training events. A
    tree needs at least 50 different events to split once, so with fewer than
    about 170 picks (about 680 training events) it cannot split, every event gets
    the same probability, and nothing is traded.

    Parameters
    ----------
    base_features:
        The base strategy's columns, which the first model uses.
    n_estimators, min_samples_leaf, max_samples, random_state:
        The same for both models.
    cutoff:
        The first model's cutoff.
    filter_cutoff:
        The second model's cutoff. ``0.5`` keeps about half of the first model's
        trades.

    Attributes
    ----------
    first_, second_:
        The two fitted models.
    """

    def __init__(
        self,
        base_features,
        n_estimators=500,
        min_samples_leaf=25,
        max_samples=0.35,
        cutoff=0.75,
        filter_cutoff=0.5,
        random_state=0,
    ):
        self.base_features = base_features
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_samples = max_samples
        self.cutoff = cutoff
        self.filter_cutoff = filter_cutoff
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y, sample_weight=None):
        """Fit both models; return self.

        The second model's events are picked by the first one's out-of-bag
        probabilities. A forest is overconfident on events it was trained on, so
        its own predictions there would look better than on new events.

        Raises nothing of its own; the errors of ``LongCutoffForest`` pass
        through.
        """
        self.first_ = self._forest(self.cutoff).fit(
            X[self.base_features], y, sample_weight=sample_weight
        )
        out_of_bag = self.first_.forest_.oob_decision_function_[:, 1]
        picked = out_of_bag > self.first_.cutoff_
        self.second_ = self._forest(self.filter_cutoff).fit(
            X[picked],
            np.asarray(y)[picked],
            sample_weight=(
                None if sample_weight is None else np.asarray(sample_weight)[picked]
            ),
        )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return 1 (long) where both models say 1, else 0 (no trade)."""
        return self.first_.predict(X[self.base_features]) * self.second_.predict(X)

    def _forest(self, cutoff: float) -> LongCutoffForest:
        return LongCutoffForest(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_samples=self.max_samples,
            cutoff=cutoff,
            random_state=self.random_state,
        )
