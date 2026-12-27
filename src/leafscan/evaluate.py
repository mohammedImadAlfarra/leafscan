"""Metrics shared by training (validation) and evaluation.

Phase 5: validation metrics. Phase 7: confusion analysis, calibration (ECE, reliability bins) and
temperature scaling for the one-time test evaluation.
macro-F1 is the primary metric.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from itertools import pairwise
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from leafscan.inference import softmax as softmax  # shared with the apps


def classification_metrics(
    y_true: Sequence[int] | np.ndarray, y_pred: Sequence[int] | np.ndarray, classes: list[str]
) -> dict[str, Any]:
    """Accuracy, macro-F1 and per-class precision/recall/F1 over ALL classes.

    ``labels`` is fixed to every class id, so a class that is never predicted counts as F1 = 0
    instead of silently disappearing from the macro average.
    """
    labels = list(range(len(classes)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(classes)
        },
    }


def majority_class(train_labels: Sequence[int]) -> int:
    """C0 sanity floor: the most frequent class in the training split."""
    return Counter(train_labels).most_common(1)[0][0]


def confusion_counts(
    y_true: Sequence[int] | np.ndarray, y_pred: Sequence[int] | np.ndarray, n_classes: int
) -> np.ndarray:
    """(n_classes, n_classes) counts: row = true class, column = predicted class."""
    return np.asarray(confusion_matrix(y_true, y_pred, labels=list(range(n_classes))))


def top_confused_pairs(cm: np.ndarray, classes: list[str], k: int) -> list[dict[str, Any]]:
    """The ``k`` largest off-diagonal cells (true -> predicted), ties broken by class names."""
    pairs: list[dict[str, Any]] = [
        {"true": classes[i], "predicted": classes[j], "count": int(cm[i, j])}
        for i in range(len(classes))
        for j in range(len(classes))
        if i != j and cm[i, j] > 0
    ]
    pairs.sort(key=lambda p: (-p["count"], p["true"], p["predicted"]))
    return pairs[:k]


def reliability_bins(probs: np.ndarray, labels: np.ndarray, n_bins: int) -> list[dict[str, float]]:
    """Equal-width confidence bins ``(lo, hi]``: count, mean confidence and accuracy of each."""
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    for lo, hi in pairwise(edges):
        in_bin = (conf > lo) & (conf <= hi)
        n = int(in_bin.sum())
        bins.append(
            {
                "lo": float(lo),
                "hi": float(hi),
                "count": n,
                "confidence": float(conf[in_bin].mean()) if n else 0.0,
                "accuracy": float(correct[in_bin].mean()) if n else 0.0,
            }
        )
    return bins


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int) -> float:
    """ECE = sum_b (|B_b| / N) * |acc(B_b) - conf(B_b)| over equal-width confidence bins."""
    n = len(labels)
    return float(
        sum(
            b["count"] / n * abs(b["accuracy"] - b["confidence"])
            for b in reliability_bins(probs, labels, n_bins)
        )
    )


def nll(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    """Mean negative log-likelihood (cross-entropy) of the true labels."""
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(-log_p[np.arange(len(labels)), labels].mean())


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Temperature scaling: the single T > 0 that minimizes NLL on the given (validation) logits.

    Searched over log T in [-3, 3] (T between 0.05 and 20), so T stays positive. Dividing all logits
    by one T never changes the argmax: accuracy and F1 are unchanged, only confidence moves.
    """
    res = minimize_scalar(
        lambda log_t: nll(logits, labels, float(np.exp(log_t))),
        bounds=(-3.0, 3.0),
        method="bounded",
    )
    return float(np.exp(res.x))
