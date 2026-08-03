from __future__ import annotations

import csv
import logging
from joblib import load as joblib_load
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pandas as pd

logger = logging.getLogger(__name__)


class Client:
    """Represents a hospital client in the federated learning simulation."""

    def __init__(
        self,
        client_id: str,
        data_path: str | Path,
        models_dir: str | Path,
        target_column: str = "diabetes",
    ) -> None:
        self.client_id = client_id
        self.data_path = Path(data_path)
        self.models_dir = Path(models_dir)
        self.target_column = target_column
        self.features: List[List[float]] = []
        self.labels: List[int] = []
        self.feature_names: List[str] = []
        self.models: Dict[str, Any] = {}
        self.model_names: List[str] = [
            "RandomForest",
            "AdaBoost",
            "GradientBoosting",
            "XGBoost",
            "MLP",
        ]
        self._load_dataset()
        self._load_models()

    def _load_dataset(self) -> None:
        """Load the local CSV dataset without sending raw data to the server."""
        if not self.data_path.exists():
            raise FileNotFoundError(f"Client dataset not found: {self.data_path}")

        try:
            with self.data_path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                self.feature_names = [column for column in reader.fieldnames or [] if column != self.target_column]
                for row in reader:
                    feature_values = [float(row[column]) for column in self.feature_names]
                    label = int(float(row[self.target_column]))
                    self.features.append(feature_values)
                    self.labels.append(label)
        except Exception as exc:  # pragma: no cover - defensive path
            raise RuntimeError(f"Failed to load client dataset {self.data_path}") from exc

        if not self.features:
            raise ValueError(f"No rows found in client dataset: {self.data_path}")

    def _load_models(self) -> None:
        """Load the five trained classifiers for this client from disk."""
        model_files = {
            "RandomForest": f"{self.client_id}_RandomForest.pkl",
            "AdaBoost": f"{self.client_id}_AdaBoost.pkl",
            "GradientBoosting": f"{self.client_id}_GradientBoosting.pkl",
            "XGBoost": f"{self.client_id}_XGBoost.pkl",
            "MLP": f"{self.client_id}_MLP.pkl",
        }

        for model_name, file_name in model_files.items():
            model_path = self.models_dir / file_name
            if not model_path.exists():
                raise FileNotFoundError(f"Trained model not found: {model_path}")

            try:
                with model_path.open("rb") as handle:
                    self.models[model_name] = joblib_load(handle)
            except Exception as exc:  # pragma: no cover - defensive path
                raise RuntimeError(
                    f"Failed to load trained model {model_path.name}. The original artifact must be recoverable, "
                    "not replaced with a fallback estimator."
                ) from exc

    def _predict_probabilities(self, model: Any, feature_vector: Sequence[float]) -> float:
        """Return the positive-class probability for a single sample."""
        model_input: Any = [list(feature_vector)]
        expected_names = list(getattr(model, "feature_names_in_", []))
        if expected_names and self.feature_names and len(feature_vector) == len(self.feature_names):
            value_map = {name: float(value) for name, value in zip(self.feature_names, feature_vector)}
            if all(name in value_map for name in expected_names):
                model_input = pd.DataFrame([[value_map[name] for name in expected_names]], columns=expected_names)

        try:
            probabilities = model.predict_proba(model_input)[0]
        except AttributeError as exc:
            raise AttributeError(f"Model {type(model).__name__} does not support predict_proba") from exc

        if len(probabilities) < 2:
            classes = list(getattr(model, "classes_", []))
            if classes == [0]:
                return 0.0
            if classes == [1]:
                return 1.0
            return float(probabilities[0])

        if len(model.classes_) >= 2 and 1 in model.classes_:
            positive_index = int(list(model.classes_).index(1))
            return float(probabilities[positive_index])

        return float(probabilities[-1])

    def predict_single(self, feature_vector: Sequence[float]) -> Dict[str, Any]:
        """Generate probabilities for one sample using every local model."""
        probabilities: Dict[str, float] = {}
        for model_name in self.model_names:
            model = self.models[model_name]
            probabilities[model_name] = self._predict_probabilities(model, feature_vector)

        return {
            "client_id": self.client_id,
            "probabilities": probabilities,
        }

    def predict_dataset(self) -> Dict[str, Any]:
        """Generate local prediction probabilities for the full local dataset."""
        predictions: List[Dict[str, float]] = []
        for feature_vector in self.features:
            predictions.append(self.predict_single(feature_vector)["probabilities"])

        return {
            "client_id": self.client_id,
            "predictions": predictions,
            "labels": self.labels,
        }

    def evaluate_local(self) -> Dict[str, Any]:
        """Generate local evaluation metrics for the client."""
        predictions = []
        for feature_vector in self.features:
            prediction = self.predict_single(feature_vector)["probabilities"]
            aggregated_probability = sum(prediction.values()) / len(prediction)
            predictions.append(1 if aggregated_probability >= 0.5 else 0)

        from metrics import (
            accuracy_score,
            confusion_matrix,
            f1_score,
            precision_score,
            recall_score,
            roc_auc_score,
        )

        return {
            "client_id": self.client_id,
            "accuracy": accuracy_score(self.labels, predictions),
            "precision": precision_score(self.labels, predictions),
            "recall": recall_score(self.labels, predictions),
            "f1": f1_score(self.labels, predictions),
            "roc_auc": roc_auc_score(self.labels, predictions),
            "confusion_matrix": confusion_matrix(self.labels, predictions),
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    client = Client("Client_1", "Federated_Clients/Client_1.csv", "trained_models")
    print(client.evaluate_local())
