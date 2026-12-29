"""Classical Scikit-learn baselines for imbalanced fraud and anomaly detection."""

from __future__ import annotations

import time
from typing import Dict, Tuple

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression


class SklearnAnomalyBaselines:
    """Fits supervised LogisticRegression and unsupervised IsolationForest baselines."""

    def __init__(self, contamination: float = 0.025, seed: int = 42) -> None:
        self.logreg = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)
        self.iso_forest = IsolationForest(
            n_estimators=160,
            contamination=contamination,
            random_state=seed,
        )
        self.trained = False

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict[str, float]:
        t0 = time.perf_counter()
        self.logreg.fit(X_train, y_train)
        # Train IsolationForest strictly on normal transactions for true anomaly framing
        normal_X = X_train[y_train == 0]
        self.iso_forest.fit(normal_X if len(normal_X) >= 50 else X_train)
        self.trained = True
        return {"train_ms": round((time.perf_counter() - t0) * 1000, 1)}

    def predict_scores(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return continuous anomaly probabilities/scores in [0, 1] for LogReg and IsolationForest."""
        logreg_scores = self.logreg.predict_proba(X)[:, 1]
        # decision_function: higher = more normal -> negate and squash via sigmoid
        raw_if = -self.iso_forest.decision_function(X)
        iso_scores = 1.0 / (1.0 + np.exp(-3.5 * raw_if))
        return logreg_scores.astype(np.float64), iso_scores.astype(np.float64)
