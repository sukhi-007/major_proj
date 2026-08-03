from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

INITIAL_WEIGHT = 0.20
MODEL_NAMES = ["RandomForest", "AdaBoost", "GradientBoosting", "XGBoost", "MLP"]
SUMMARY_MODEL_NAMES = {
    "RandomForest": "Random Forest",
    "AdaBoost": "AdaBoost",
    "GradientBoosting": "Gradient Boosting",
    "XGBoost": "XGBoost",
    "MLP": "MLP",
}


def initialize_weights() -> Dict[str, float]:
    """Initialize equal weights for all classifiers."""
    return {model_name: INITIAL_WEIGHT for model_name in MODEL_NAMES}


def load_model_summary(path: str | Path) -> Dict[str, Dict[str, float]]:
    """Load validation metrics for all classifiers from the stored summary CSV."""
    summary_path = Path(path)
    if not summary_path.exists():
        raise FileNotFoundError(f"Model summary not found: {summary_path}")

    reverse_name_map = {display: internal for internal, display in SUMMARY_MODEL_NAMES.items()}
    summary: Dict[str, Dict[str, float]] = {}

    with summary_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            display_name = row.get("Model", "")
            if display_name not in reverse_name_map:
                continue

            internal_name = reverse_name_map[display_name]
            summary[internal_name] = {
                "accuracy": float(row["Accuracy"]),
                "precision": float(row["Precision"]),
                "recall": float(row["Recall"]),
                "f1": float(row["F1-Score"]),
                "roc_auc": float(row["ROC-AUC"]),
            }

    missing = [name for name in MODEL_NAMES if name not in summary]
    if missing:
        raise ValueError(f"Missing validation rows for: {', '.join(missing)}")

    return summary


def compute_metric_scores(validation_metrics: Mapping[str, Mapping[str, float]]) -> Dict[str, float]:
    """Convert validation metrics into a single composite score per classifier."""
    required_metrics = ("accuracy", "precision", "recall", "f1", "roc_auc")
    composite_scores: Dict[str, float] = {}

    for model_name in MODEL_NAMES:
        metrics = validation_metrics.get(model_name)
        if metrics is None:
            raise ValueError(f"Missing metrics for classifier: {model_name}")

        composite_scores[model_name] = (
            0.15 * float(metrics["accuracy"])
            + 0.15 * float(metrics["precision"])
            + 0.20 * float(metrics["recall"])
            + 0.25 * float(metrics["f1"])
            + 0.25 * float(metrics["roc_auc"])
        )

        for metric_name in required_metrics:
            if metric_name not in metrics:
                raise ValueError(f"Metric '{metric_name}' missing for classifier '{model_name}'")

    return composite_scores


def normalize_scores(scores: Mapping[str, float]) -> Dict[str, float]:
    """Normalize scores to a probability-like weight distribution."""
    if not scores:
        raise ValueError("At least one score is required")

    min_score = min(scores.values())
    max_score = max(scores.values())
    score_span = max_score - min_score
    if score_span == 0:
        return {model_name: 1.0 / len(scores) for model_name in scores}

    shifted = {model_name: value - min_score for model_name, value in scores.items()}
    total = sum(shifted.values())
    if total <= 0:
        return {model_name: 1.0 / len(scores) for model_name in scores}

    return {model_name: value / total for model_name, value in shifted.items()}


def update_weights(
    previous_weights: Dict[str, float], scores: Dict[str, float], alpha: float = 0.80,) -> Dict[str, float]:
    """
    Update classifier weights using the previous round's weights.

    W(t+1) = alpha * W(t) + (1-alpha) * NormalizedScore
    """

    if set(previous_weights.keys()) != set(scores.keys()):
        raise ValueError("Weights and scores must refer to the same classifiers")

    normalized_scores = normalize_scores(scores)

    updated_weights = {}

    for model_name in MODEL_NAMES:
        updated_weights[model_name] = (
            alpha * previous_weights[model_name]
            + (1 - alpha) * normalized_scores[model_name]
        )

    total = sum(updated_weights.values())

    return {
        model: weight / total
        for model, weight in updated_weights.items()
    }

def compute_weighted_prediction(probabilities: Dict[str, float], weights: Dict[str, float]) -> Tuple[float, float]:
    """Compute the weighted average probability and the final label."""
    if set(probabilities.keys()) != set(weights.keys()):
        raise ValueError("Probabilities and weights must refer to the same classifiers")

    weighted_score = sum(weights[model_name] * probabilities[model_name] for model_name in MODEL_NAMES)
    label = 1 if weighted_score >= 0.5 else 0
    return weighted_score, label


def compute_confidence_score(weighted_probability: float) -> float:
    """Convert the weighted prediction probability into a confidence score."""
    return max(0.0, min(1.0, abs(weighted_probability - 0.5) * 2.0))


def apply_wco(probabilities: Dict[str, float],performance_scores: Dict[str, float],previous_weights: Dict[str, float],) -> Dict[str, object]:
    """
    Apply WCO using weights from the previous communication round.
    """

    updated_weights = update_weights(
        previous_weights,
        performance_scores
    )

    weighted_probability, predicted_label = compute_weighted_prediction(
        probabilities,
        updated_weights
    )

    confidence = compute_confidence_score(weighted_probability)

    return {
        "weights": updated_weights,
        "weighted_probability": weighted_probability,
        "predicted_label": predicted_label,
        "confidence_score": confidence,
    }