from __future__ import annotations

from typing import Dict, List, Sequence, Tuple


from typing import Dict, List, Sequence


def aggregate_predictions(client_predictions: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """
    Aggregate probabilities from all clients and create
    a Global Model object for each classifier.
    """

    if not client_predictions:
        raise ValueError("At least one client prediction is required")

    client_count = len(client_predictions)

    aggregated: Dict[str, List[float]] = {}

    for payload in client_predictions:
        probabilities = payload["probabilities"]

        for model_name, probability in probabilities.items():
            aggregated.setdefault(model_name, []).append(float(probability))

    global_models = {}

    for model_name, values in aggregated.items():

        average_probability = sum(values) / len(values)

        global_models[model_name] = {
            "probability": average_probability,
            "client_count": client_count,
            "communication_round": 1
        }

    return {
        "global_models": global_models,
        "client_count": client_count
    }





def aggregate_weights(client_weight_updates: Sequence[Dict[str, float]]) -> Dict[str, float]:
    """Average classifier weights received from clients."""
    if not client_weight_updates:
        raise ValueError("At least one weight update is required")

    all_models = set()
    for update in client_weight_updates:
        all_models.update(update.keys())

    aggregated_weights: Dict[str, float] = {}
    for model_name in sorted(all_models):
        values = [update.get(model_name, 0.0) for update in client_weight_updates]
        aggregated_weights[model_name] = sum(values) / len(values)

    return aggregated_weights
