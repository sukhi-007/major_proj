from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Sequence

from client import Client
from wco import apply_wco, compute_metric_scores, load_model_summary

logger = logging.getLogger(__name__)


# ============================================================
# Heart Disease Risk Assessment
# ============================================================
def calculate_heart_risk(
    diabetes_probability: float,
    age: float,
    bmi: float,
    hypertension: int,
) -> tuple[float, str]:
    """
    Computes Heart Disease Risk Score using:
    Heart Risk Score =
        0.6 × Diabetes Probability +
        0.2 × Age Factor +
        0.1 × BMI Factor +
        0.1 × Hypertension Factor
    """

    # ---------------- Age Factor ----------------
    if age < 40:
        age_factor = 20
    elif age < 60:
        age_factor = 60
    else:
        age_factor = 100

    # ---------------- BMI Factor ----------------
    if bmi < 25:
        bmi_factor = 20
    elif bmi < 30:
        bmi_factor = 60
    else:
        bmi_factor = 100

    # ---------------- Hypertension Factor ----------------
    hypertension_factor = 100 if hypertension == 1 else 0

    # ---------------- Heart Risk Score ----------------
    heart_score = (
        0.6 * diabetes_probability +
        0.2 * age_factor +
        0.1 * bmi_factor +
        0.1 * hypertension_factor
    )

    # Keep within 0–100
    heart_score = max(0, min(heart_score, 100))

    # ---------------- Risk Category ----------------
    if heart_score < 40:
        heart_risk = "Low"
    elif heart_score < 70:
        heart_risk = "Moderate"
    else:
        heart_risk = "High"

    return round(heart_score, 2), heart_risk


# ============================================================
# Diabetes Prediction
# ============================================================
def predict_single_patient(
    client_id: str,
    feature_vector: Sequence[float],
    data_path: str | Path,
    models_dir: str | Path,
) -> Dict[str, Any]:
    """Load a client's trained models, generate probabilities,
    apply WCO, and estimate heart disease risk."""

    client = Client(
        client_id=client_id,
        data_path=data_path,
        models_dir=models_dir,
    )

    probabilities_payload = client.predict_single(list(feature_vector))
    probabilities = probabilities_payload["probabilities"]

    summary_path = Path(__file__).resolve().parent / "model_summary.csv"

    performance_scores = compute_metric_scores(
        load_model_summary(summary_path)
    )

    result = apply_wco(
        probabilities,
        performance_scores
    )

    # ============================================================
    # Extract Required Features
    # ============================================================
    age = float(feature_vector[2])
    bmi = float(feature_vector[3])
    hypertension = int(feature_vector[5])

    diabetes_probability = result["weighted_probability"] * 100

    # ============================================================
    # Heart Disease Risk
    # ============================================================
    heart_score, heart_risk = calculate_heart_risk(
        diabetes_probability,
        age,
        bmi,
        hypertension,
    )

    return {
        "client_id": client_id,
        "predicted_class": result["predicted_label"],
        "prediction_probability": result["weighted_probability"],
        "confidence_score": result["confidence_score"],
        "classifier_weights": result["weights"],

        # ---------- New Fields ----------
        "heart_score": heart_score,
        "heart_risk": heart_risk,
    }


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    sample = [0.5, 0.4, 45, 27.5, 0.3, 1, 0.0, 1.0]

    print(
        predict_single_patient(
            "Client_1",
            sample,
            "Federated_Clients/Client_1.csv",
            "trained_models",
        )
    )