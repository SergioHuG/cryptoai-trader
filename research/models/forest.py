"""LongCutoffForest -- the S3 model, with its trade cutoff (ADR-065).

S3 strategies 1 to 3 use one random forest with fixed settings, and go long
only on the events it rates highest. The backtest engine calls ``predict()``
and nothing else (ADR-031), so the cutoff that turns a probability into a trade
lives inside the estimator.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier

__all__ = ["LongCutoffForest"]


def _check_features(X: pd.DataFrame) -> None:
    """Raise ValueError if X has a missing or infinite value. sklearn's forest
    accepts NaN and would train on it silently; here a NaN means a feature was
    used before its warm-up ended."""
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError(
            "LongCutoffForest: X has a missing or infinite value -- drop the "
            "events before every feature's warm-up has ended."
        )


class LongCutoffForest(BaseEstimator):
    """Random forest that goes long above an out-of-bag probability cutoff.

    The settings are fixed by ADR-065 and are not to be tuned: every value
    tried would be another trial. Besides the arguments below, the forest uses
    ``criterion="entropy"``, ``max_features=None``,
    ``class_weight="balanced_subsample"`` and ``oob_score=True``.

    Parameters
    ----------
    n_estimators, min_samples_leaf, max_samples, random_state:
        Passed to ``RandomForestClassifier``.
    cutoff:
        Quantile of the training events' out-of-bag up-probabilities above
        which an event is traded. ``0.75`` trades about the top quarter.

    Attributes
    ----------
    forest_:
        The fitted ``RandomForestClassifier``. Class 1 is "up", class 0 is
        everything else.
    cutoff_:
        The up-probability an event must exceed to be traded (``float``).

    ``y`` may be the triple-barrier label itself: 1 is "up", and 0 and -1 are
    both "not up".
    """

    def __init__(
        self,
        n_estimators=500,
        min_samples_leaf=25,
        max_samples=0.35,
        cutoff=0.75,
        random_state=0,
    ):
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_samples = max_samples
        self.cutoff = cutoff
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y, sample_weight=None):
        """Fit the forest and set the cutoff; return self.

        ``cutoff_`` comes from the out-of-bag probabilities of the training
        events only: each event is scored by the trees that did not train on
        it, and test events are never seen.

        Raises
        ------
        ValueError
            If ``X`` has a missing or infinite value, if the target does not
            have both classes, or if a training event was never out of bag.
        """
        _check_features(X)
        up = (np.asarray(y) == 1).astype(int)
        if up.min() == up.max():
            raise ValueError(
                "LongCutoffForest: y must hold both events that went up "
                "(label 1) and events that did not."
            )
        self.forest_ = RandomForestClassifier(
            n_estimators=self.n_estimators,
            criterion="entropy",
            max_features=None,
            min_samples_leaf=self.min_samples_leaf,
            max_samples=self.max_samples,
            class_weight="balanced_subsample",
            oob_score=True,
            random_state=self.random_state,
        ).fit(X, up, sample_weight=sample_weight)
        out_of_bag = self.forest_.oob_decision_function_
        # sklearn only warns, and gives such an event 0 for both classes.
        never = int((out_of_bag.sum(axis=1) == 0).sum())
        if never:
            raise ValueError(
                f"LongCutoffForest: {never} training event(s) were never out of "
                f"bag, so the cutoff cannot be set -- use more trees."
            )
        self.cutoff_ = float(np.quantile(out_of_bag[:, 1], self.cutoff))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return 1 (long) where the up-probability is strictly above
        ``cutoff_``, else 0 (no trade).

        Raises
        ------
        ValueError
            If ``X`` has a missing or infinite value.
        """
        _check_features(X)
        return (self.forest_.predict_proba(X)[:, 1] > self.cutoff_).astype(int)
