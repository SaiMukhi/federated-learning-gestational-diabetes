"""Flower client for one simulated hospital/device."""

import argparse
from pathlib import Path

import flwr as fl
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss

from model import create_model, get_model_parameters, set_model_parameters


ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
FEATURE_COLUMNS = [
    "age",
    "ethnicity",
    "previous_diabetes",
    "mean_diastolic_bp",
    "mean_systolic_bp",
    "visceral_fat",
    "gestational_age_at_assessment",
    "pregnancies",
    "first_fasting_glucose",
    "pregestational_bmi",
]
TARGET_COLUMN = "gdm"


class GDMClient(fl.client.NumPyClient):
    """A client that keeps its training data on the local machine."""

    def __init__(self, client_id: int) -> None:
        self.client_id = client_id
        path = PROCESSED_DIR / f"client_{client_id}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"Client data not found at {path}. Run preprocess.py first."
            )

        df = pd.read_csv(path)
        self.X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        self.y = df[TARGET_COLUMN].to_numpy(dtype=np.int64)
        self.model = create_model()

    def get_parameters(self, config):
        """Return local model parameters when Flower asks for them."""
        if hasattr(self.model, "coef_"):
            return get_model_parameters(self.model)
        return [
            np.zeros((1, self.X.shape[1]), dtype=np.float64),
            np.zeros((1,), dtype=np.float64),
        ]

    def fit(self, parameters, config):
        """Train locally and return only model parameters, not raw data."""
        set_model_parameters(self.model, parameters)
        self.model.fit(self.X, self.y)

        predictions = self.model.predict(self.X)
        accuracy = accuracy_score(self.y, predictions)
        probabilities = self.model.predict_proba(self.X)[:, 1]
        loss = log_loss(self.y, probabilities, labels=[0, 1])

        print(
            f"Client {self.client_id} | local rows={len(self.y)} | "
            f"accuracy={accuracy:.4f} | loss={loss:.4f}"
        )

        return get_model_parameters(self.model), len(self.y), {
            "accuracy": float(accuracy),
            "loss": float(loss),
        }

    def evaluate(self, parameters, config):
        """Evaluate the received global model on this client's local data."""
        set_model_parameters(self.model, parameters)
        probabilities = self.model.predict_proba(self.X)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        accuracy = accuracy_score(self.y, predictions)
        loss = log_loss(self.y, probabilities, labels=[0, 1])
        return float(loss), len(self.y), {"accuracy": float(accuracy)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Start one GDM Flower client")
    parser.add_argument(
        "--client-id",
        type=int,
        required=True,
        choices=[0, 1, 2],
        help="Simulated client ID: 0, 1, or 2",
    )
    parser.add_argument(
        "--server-address",
        default="127.0.0.1:8080",
        help="Flower server address",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client = GDMClient(args.client_id)
    fl.client.start_client(
        server_address=args.server_address,
        client=client.to_client(),
        insecure=True,
    )


if __name__ == "__main__":
    main()
