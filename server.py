from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from fedavg import aggregate_predictions
from wco import (
    compute_metric_scores,
    initialize_weights,
    load_model_summary,
    update_weights,
)

logger = logging.getLogger(__name__)


class FederatedServer:
    """Coordinates communication between hospital clients."""

    def __init__(self, clients: Optional[Sequence[Any]] = None) -> None:

        self.clients: List[Any] = list(clients or [])
        self.rounds: int = 0

        # Global classifier outputs
        self.global_models: Dict[str, Dict[str, float]] = {}

        # Performance scores loaded once
        self._performance_scores: Optional[Dict[str, float]] = None

        # Current WCO weights (persist across rounds)
        self.current_weights: Dict[str, float] = initialize_weights()

        # History of weights
        self.weight_history: List[Dict[str, float]] = []

    def register_client(self, client: Any) -> None:
        self.clients.append(client)

    def collect_client_predictions(
        self,
        sample_index: int = 0,
    ) -> List[Dict[str, Any]]:

        if not self.clients:
            raise ValueError("No clients registered")

        payloads = []

        for client in self.clients:

            if sample_index >= len(client.features):
                raise IndexError(
                    f"Sample index {sample_index} out of range for {client.client_id}"
                )

            payloads.append(
                client.predict_single(
                    client.features[sample_index]
                )
            )

        return payloads

    def _load_performance_scores(self) -> Dict[str, float]:

        if self._performance_scores is not None:
            return self._performance_scores

        summary_path = (
            Path(__file__).resolve().parent
            / "model_summary.csv"
        )

        metrics = load_model_summary(summary_path)

        self._performance_scores = compute_metric_scores(metrics)

        return self._performance_scores

    def run_round(
        self,
        rounds: int = 1,
        sample_index: int = 0,
    ) -> Dict[str, Any]:

        self.rounds = rounds

        # Collect predictions
        predictions_payload = self.collect_client_predictions(sample_index)

        # FedAvg
        fedavg_result = aggregate_predictions(predictions_payload)

        self.global_models = fedavg_result["global_models"]

        # Current validation scores
        performance_scores = self._load_performance_scores()

        # -------- WCO UPDATE --------
        self.current_weights = update_weights(
            self.current_weights,
            performance_scores,
        )

        self.weight_history.append(
            self.current_weights.copy()
        )

        # Attach weights to every global classifier
        for model_name in self.global_models:

            self.global_models[model_name]["weight"] = \
                self.current_weights[model_name]

        return {

            "round": rounds,

            "global_models": self.global_models,

            "weights": self.current_weights,

            "weight_history": self.weight_history,

        }


if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)

    print("Federated Server Ready")