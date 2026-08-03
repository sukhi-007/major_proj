from __future__ import annotations

import math
from typing import List, Sequence, Tuple


def accuracy_score(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Compute binary classification accuracy."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if not y_true:
        return 0.0
    correct = sum(int(actual == predicted) for actual, predicted in zip(y_true, y_pred))
    return correct / len(y_true)


def precision_score(y_true: Sequence[int], y_pred: Sequence[int], zero_division: float = 0.0) -> float:
    """Compute binary classification precision."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    true_positive = sum(1 for actual, predicted in zip(y_true, y_pred) if actual == 1 and predicted == 1)
    false_positive = sum(1 for actual, predicted in zip(y_true, y_pred) if actual == 0 and predicted == 1)
    denominator = true_positive + false_positive
    if denominator == 0:
        return zero_division
    return true_positive / denominator


def recall_score(y_true: Sequence[int], y_pred: Sequence[int], zero_division: float = 0.0) -> float:
    """Compute binary classification recall."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    true_positive = sum(1 for actual, predicted in zip(y_true, y_pred) if actual == 1 and predicted == 1)
    false_negative = sum(1 for actual, predicted in zip(y_true, y_pred) if actual == 1 and predicted == 0)
    denominator = true_positive + false_negative
    if denominator == 0:
        return zero_division
    return true_positive / denominator


def f1_score(y_true: Sequence[int], y_pred: Sequence[int], zero_division: float = 0.0) -> float:
    """Compute binary classification F1 score."""
    precision = precision_score(y_true, y_pred, zero_division=zero_division)
    recall = recall_score(y_true, y_pred, zero_division=zero_division)
    if precision + recall == 0:
        return zero_division
    return 2 * precision * recall / (precision + recall)


def roc_auc_score(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Compute ROC-AUC using a simple ranking-based implementation."""
    if len(y_true) != len(y_score):
        raise ValueError("y_true and y_score must have the same length")
    if not y_true:
        return 0.0

    positive_scores = [score for actual, score in zip(y_true, y_score) if actual == 1]
    negative_scores = [score for actual, score in zip(y_true, y_score) if actual == 0]

    if not positive_scores or not negative_scores:
        return 0.0

    total_pairs = 0
    concordant_pairs = 0
    for pos_score in positive_scores:
        for neg_score in negative_scores:
            total_pairs += 1
            if pos_score > neg_score:
                concordant_pairs += 1
            elif pos_score == neg_score:
                concordant_pairs += 0.5

    return concordant_pairs / total_pairs


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int]) -> List[List[int]]:
    """Return a 2x2 confusion matrix as [[TN, FP], [FN, TP]]."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    true_negative = sum(1 for actual, predicted in zip(y_true, y_pred) if actual == 0 and predicted == 0)
    false_positive = sum(1 for actual, predicted in zip(y_true, y_pred) if actual == 0 and predicted == 1)
    false_negative = sum(1 for actual, predicted in zip(y_true, y_pred) if actual == 1 and predicted == 0)
    true_positive = sum(1 for actual, predicted in zip(y_true, y_pred) if actual == 1 and predicted == 1)
    return [[true_negative, false_positive], [false_negative, true_positive]]


if __name__ == "__main__":
    y_true = [1, 0, 1, 0]
    y_pred = [1, 0, 0, 0]
    print(accuracy_score(y_true, y_pred))
    print(confusion_matrix(y_true, y_pred))
