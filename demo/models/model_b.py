"""Model B — LightGBM tabular baseline.

28 tabular features (Tier 1 + Tier 2 MNAR pair + NLP risk score).
Target: deteriorated_24h.

Serves as an interpretable comparison against Model A's multimodal fusion.
LightGBM handles the mild class imbalance natively via class_weight='balanced'
and is robust to the op_duration_h / surgery_enc multicollinearity (r=0.77).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.base import BaseEstimator, ClassifierMixin

TARGET = "deteriorated_24h"

FEATURES = [
    # Demographics
    "age", "sex_enc",
    # Surgical context
    "surgery_enc", "urgency_enc", "asa_class", "op_duration_h", "transfused",
    # Comorbidities
    "has_diabetes", "has_hypertension",
    # Pre-op labs
    "preop_creatinine", "preop_wbc", "preop_lactate",
    # ICU severity
    "sofa_score",
    # Vitals aggregates
    "hr_mean", "hr_std", "rr_mean", "rr_std",
    "spo2_mean", "spo2_min", "sbp_mean", "temp_mean",
    # ICU labs
    "icu_lactate", "icu_creatinine", "icu_wbc", "icu_bilirubin",
    # Administrative
    "icu_hours", "has_notes",
    # MNAR pair
    "blood_loss_imputed", "blood_loss_missing",
    # NLP risk score (0 when notes absent)
    "note_risk_score_filled",
]


class ModelB(BaseEstimator, ClassifierMixin):
    """LightGBM classifier on tabular features only."""

    def __init__(
        self,
        n_estimators: int = 400,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        min_child_samples: int = 20,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.random_state = random_state
        self._model: lgb.LGBMClassifier | None = None
        self.classes_ = np.array([0, 1])

    def fit(self, X: pd.DataFrame, y) -> "ModelB":
        self._model = lgb.LGBMClassifier(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            min_child_samples=self.min_child_samples,
            class_weight="balanced",
            random_state=self.random_state,
            verbosity=-1,
        )
        self._model.fit(X[FEATURES].values, y)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self._model.predict_proba(X[FEATURES].values)

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    def feature_importance(self) -> pd.Series:
        imp = self._model.feature_importances_
        return pd.Series(imp, index=FEATURES).sort_values(ascending=False)


def build_model_b() -> ModelB:
    return ModelB()