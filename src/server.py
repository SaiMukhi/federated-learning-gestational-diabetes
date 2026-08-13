"""Flower server using Federated Averaging (FedAvg)."""

import json
from pathlib import Path

import flwr as fl
import numpy as np
import pandas as pd
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays

from model import initial_parameters


ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "results"
NUM_CLIENTS = 3
NUM_ROUNDS = 5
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


class SaveParametersFedAvg(fl.server.strategy.FedAvg):
    """FedAvg strategy that saves the global model after every round."""

    def aggregate_fit(self, server_round, results, failures):
        aggregated_parameters, aggregated_metrics = super().aggregate_fit(
            server_round, results, failures
        )

        if aggregated_parameters is not None:
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            arrays = parameters_to_ndarrays(aggregated_parameters)
            np.savez(
                RESULTS_DIR / "global_model.npz",
                coefficients=arrays[0],
                intercept=arrays[1],
            )

            print(f"Saved global model after round {server_round}.")

        return aggregated_parameters, aggregated_metrics

    def aggregate_evaluate(self, server_round, results, failures):
        """Aggregate client evaluation metrics and save them for plotting."""
        loss, metrics = super().aggregate_evaluate(server_round, results, failures)

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        path = RESULTS_DIR / "federated_history.json"
        history = []
        if path.exists():
            with open(path, "r", encoding="utf-8") as file:
                history = json.load(file)

        history.append(
            {
                "round": int(server_round),
                "loss": None if loss is None else float(loss),
                "accuracy": None
                if metrics.get("accuracy") is None
                else float(metrics["accuracy"]),
            }
        )
        with open(path, "w", encoding="utf-8") as file:
            json.dump(history, file, indent=2)

        return loss, metrics


def main() -> None:
    """Start the Flower server."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # Clear old history so a new experiment is easy to identify.
    history_file = RESULTS_DIR / "federated_history.json"
    if history_file.exists():
        history_file.unlink()

    sample_client = pd.read_csv(PROCESSED_DIR / "client_0.csv")
    num_features = len(sample_client[FEATURE_COLUMNS].columns)

    strategy = SaveParametersFedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=NUM_CLIENTS,
        min_evaluate_clients=NUM_CLIENTS,
        min_available_clients=NUM_CLIENTS,
        initial_parameters=ndarrays_to_parameters(
            initial_parameters(num_features)
        ),
    )

    print("Starting Flower FedAvg server...")
    print(f"Clients required: {NUM_CLIENTS}")
    print(f"Federated rounds: {NUM_ROUNDS}")
    print("Waiting for all clients to connect...")

    # This is the simple, beginner-friendly Flower gRPC server API.
    # Flower currently also supports the newer SuperLink/SuperNode architecture.
    fl.server.start_server(
        server_address="127.0.0.1:8080",
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
    )

    print("Federated training finished.")
    print(f"Final model file: {RESULTS_DIR / 'global_model.npz'}")
    print(f"History file: {RESULTS_DIR / 'federated_history.json'}")


if __name__ == "__main__":
    main()
