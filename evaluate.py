"""Evaluation and benchmarking metrics for Sentinel anomaly detection models."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)


def find_optimal_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Return the score threshold that maximizes F1 on the precision-recall curve."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, scores)
    if len(thresholds) == 0:
        return 0.5
    denom = precisions[:-1] + recalls[:-1]
    f1_scores = np.where(denom > 0, 2.0 * precisions[:-1] * recalls[:-1] / denom, 0.0)
    best_idx = int(np.argmax(f1_scores))
    return float(np.clip(thresholds[best_idx], 0.01, 0.99))


def evaluate_model(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float = 0.5,
) -> Dict:
    """Compute ranking metrics (PR-AUC, ROC-AUC) and thresholded confusion metrics."""
    clean_scores = np.nan_to_num(scores, nan=0.0, posinf=1.0, neginf=0.0)
    preds = (clean_scores >= threshold).astype(np.int32)

    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (
        float(2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )

    pr_auc = float(average_precision_score(y_true, clean_scores))
    roc_auc = float(roc_auc_score(y_true, clean_scores))
    optimal_threshold = find_optimal_threshold(y_true, clean_scores)

    return {
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "optimal_threshold": round(optimal_threshold, 4),
        "flagged_count": int(tp + fp),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def evaluate_all(
    y_test: np.ndarray,
    logreg_scores: np.ndarray,
    iso_scores: np.ndarray,
    torch_scores: np.ndarray,
    train_times_ms: Dict[str, float],
    threshold: Optional[float] = 0.5,
) -> Dict:
    """Benchmark LogisticRegression, IsolationForest, and PyTorch Autoencoder."""
    active_threshold = 0.5 if threshold is None else float(np.clip(threshold, 0.01, 0.99))

    models = [
        {
            "key": "logreg",
            "name": "LogisticRegression",
            "paradigm": "Supervised Linear (Balanced)",
            "train_ms": round(float(train_times_ms.get("logreg", 0.0)), 2),
            **evaluate_model(y_test, logreg_scores, threshold=active_threshold),
        },
        {
            "key": "isoforest",
            "name": "IsolationForest",
            "paradigm": "Unsupervised Tree Isolation",
            "train_ms": round(float(train_times_ms.get("isoforest", 0.0)), 2),
            **evaluate_model(y_test, iso_scores, threshold=active_threshold),
        },
        {
            "key": "pytorch_ae",
            "name": "PyTorch Autoencoder",
            "paradigm": "Unsupervised Deep Reconstruction",
            "train_ms": round(float(train_times_ms.get("pytorch_ae", 0.0)), 2),
            **evaluate_model(y_test, torch_scores, threshold=active_threshold),
        },
    ]

    best_pr_model = max(models, key=lambda m: m["pr_auc"])["name"]
    return {
        "threshold": round(active_threshold, 4),
        "test_total": int(len(y_test)),
        "test_frauds": int(np.sum(y_test)),
        "best_pr_auc_model": best_pr_model,
        "models": models,
    }
