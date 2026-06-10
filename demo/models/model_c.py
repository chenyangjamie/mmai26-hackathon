"""Model C — Logistic Regression interpretable clinical baseline.

Same 30-feature FEATURES list as Model B (imported directly to guarantee
identical column selection). Uses balanced class weights and L2 regularisation
at C=0.1 (strong regularisation because logistic regression is more sensitive
to collinear predictors than LightGBM).

Intended use: calibration anchor and interpretability reference.
  feature_importance() exposes |coef_| so any clinician can see exactly
  which input directions the model trusts. Odds ratios derivable as exp(coef_).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from models.model_b import FEATURES, TARGET


class ModelC(BaseEstimator, ClassifierMixin):
    """Logistic Regression on the same 30 tabular features as Model B.

    A StandardScaler is embedded inside the class so the interface is identical
    to ModelB (no external preprocessing required). LR is scale-sensitive;
    LightGBM is not — hence the scaler is part of ModelC only.
    """

    def __init__(
        self,
        C: float = 0.1,
        max_iter: int = 1000,
        random_state: int = 42,
    ) -> None:
        self.C = C
        self.max_iter = max_iter
        self.random_state = random_state
        self._scaler = StandardScaler()
        self._model: LogisticRegression | None = None
        self.classes_ = np.array([0, 1])

    def fit(self, X: pd.DataFrame, y) -> "ModelC":
        X_scaled = self._scaler.fit_transform(X[FEATURES].values)
        self._model = LogisticRegression(
            C=self.C,
            max_iter=self.max_iter,
            class_weight="balanced",
            solver="lbfgs",
            random_state=self.random_state,
        )
        self._model.fit(X_scaled, y)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Call fit() first.")
        X_scaled = self._scaler.transform(X[FEATURES].values)
        return self._model.predict_proba(X_scaled)

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    def feature_importance(self) -> pd.Series:
        if self._model is None:
            raise RuntimeError("Call fit() first.")
        return pd.Series(
            np.abs(self._model.coef_[0]), index=FEATURES
        ).sort_values(ascending=False)

    def odds_ratios(self) -> pd.Series:
        """Return exp(coef_) — odds ratio per one-SD change after scaling."""
        if self._model is None:
            raise RuntimeError("Call fit() first.")
        return pd.Series(
            np.exp(self._model.coef_[0]), index=FEATURES
        ).sort_values(ascending=False)


def build_model_c() -> ModelC:
    return ModelC()
