from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any, Dict, List, Sequence

from client import Client
from wco import apply_wco, compute_metric_scores, load_model_summary

logger = logging.getLogger(__name__)


def predict_single_patient(
    client_id: str,
    feature_vector: Sequence[float],
    data_path: str | Path,
    models_dir: str | Path,
) -> Dict[str, Any]:
    """Load a client's trained models, generate probabilities, and apply WCO."""
    client = Client(client_id=client_id, data_path=data_path, models_dir=models_dir)
    probabilities_payload = client.predict_single(list(feature_vector))
    probabilities = probabilities_payload["probabilities"]
    summary_path = Path(__file__).resolve().parent / "model_summary.csv"
    performance_scores = compute_metric_scores(load_model_summary(summary_path))
    result = apply_wco(probabilities, performance_scores)
    return {
        "client_id": client_id,
        "predicted_class": result["predicted_label"],
        "prediction_probability": result["weighted_probability"],
        "confidence_score": result["confidence_score"],
        "classifier_weights": result["weights"],
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    sample = [0.5, 0.4, 0.1, 0.2, 0.3, 0.1, 0.0, 1.0]
    print(predict_single_patient("Client_1", sample, "Federated_Clients/Client_1.csv", "trained_models"))
