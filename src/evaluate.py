"""Evaluate the final federated model on the held-out test set."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from model import create_model, set_model_parameters


ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "results"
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


def load_global_model() -> LogisticRegression:
    """Load the final coefficients produced by the FedAvg server."""
    model_path = RESULTS_DIR / "global_model.npz"
    if not model_path.exists():
        raise FileNotFoundError(
            "Final global model not found. Start the server and all three clients first."
        )

    data = np.load(model_path)
    model = create_model()
    set_model_parameters(
        model,
        [data["coefficients"], data["intercept"]],
    )
    return model


def evaluate_global_model() -> dict[str, float]:
    """Calculate the required test-set metrics."""
    test_path = PROCESSED_DIR / "test.csv"
    if not test_path.exists():
        raise FileNotFoundError("Run src/preprocess.py before evaluation.")

    test_df = pd.read_csv(test_path)
    X_test = test_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=np.int64)

    model = load_global_model()
    predictions = model.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(
            precision_score(y_test, predictions, zero_division=0)
        ),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
    }

    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])

    print("\nFinal Global Model Evaluation")
    print("=" * 35)
    for name, value in metrics.items():
        print(f"{name.replace('_', ' ').title():10s}: {value:.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))
    print("Confusion matrix:")
    print(matrix)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "final_metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    pd.DataFrame(matrix, index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"]).to_csv(
        RESULTS_DIR / "confusion_matrix.csv"
    )

    save_confusion_matrix_plot(matrix)
    save_metric_plot(metrics)
    save_federated_performance_plot()

    return metrics


def save_confusion_matrix_plot(matrix: np.ndarray) -> None:
    """Save the confusion matrix heatmap."""
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted 0", "Predicted 1"],
        yticklabels=["Actual 0", "Actual 1"],
    )
    plt.title("Final Global Model - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=160)
    plt.close()


def save_metric_plot(metrics: dict[str, float]) -> None:
    """Save a bar chart of final test metrics."""
    plt.figure(figsize=(7, 4))
    names = ["Accuracy", "Precision", "Recall", "F1-score"]
    values = [
        metrics["accuracy"],
        metrics["precision"],
        metrics["recall"],
        metrics["f1_score"],
    ]
    plt.bar(names, values)
    plt.ylim(0, 1)
    plt.ylabel("Score")
    plt.title("Final Global Model Performance")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "final_metrics.png", dpi=160)
    plt.close()


def save_federated_performance_plot() -> None:
    """Plot server-side client-evaluation accuracy/loss over rounds."""
    history_path = RESULTS_DIR / "federated_history.json"
    if not history_path.exists():
        print("Federated history file not found; skipping round-performance plot.")
        return

    with open(history_path, "r", encoding="utf-8") as file:
        history = json.load(file)

    if not history:
        return

    history_df = pd.DataFrame(history)
    history_df.to_csv(RESULTS_DIR / "federated_history.csv", index=False)

    plt.figure(figsize=(7, 4))
    plt.plot(history_df["round"], history_df["accuracy"], marker="o", label="Client evaluation accuracy")
    plt.xlabel("Federated communication round")
    plt.ylabel("Aggregated accuracy")
    plt.ylim(0, 1)
    plt.title("Federated Model Performance Across Rounds")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "federated_performance.png", dpi=160)
    plt.close()


if __name__ == "__main__":
    evaluate_global_model()
