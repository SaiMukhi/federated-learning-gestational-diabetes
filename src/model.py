"""Small, explainable Logistic Regression model used by every client."""

import numpy as np
from sklearn.linear_model import LogisticRegression


CLASS_WEIGHT = "balanced"
MAX_ITER = 1000


def create_model() -> LogisticRegression:
    """Create the local/global Logistic Regression model."""
    return LogisticRegression(
        solver="liblinear",
        class_weight=CLASS_WEIGHT,
        max_iter=MAX_ITER,
        random_state=42,
        warm_start=True,
    )


def initial_parameters(num_features: int) -> list[np.ndarray]:
    """Create zero-valued model parameters for the first federated round."""
    coefficients = np.zeros((1, num_features), dtype=np.float64)
    intercept = np.zeros((1,), dtype=np.float64)
    return [coefficients, intercept]


def set_model_parameters(model: LogisticRegression, parameters: list[np.ndarray]) -> None:
    """Load Flower parameters into a scikit-learn Logistic Regression object."""
    coefficients, intercept = parameters
    model.coef_ = np.asarray(coefficients, dtype=np.float64).copy()
    model.intercept_ = np.asarray(intercept, dtype=np.float64).copy()
    model.classes_ = np.array([0, 1])
    model.n_features_in_ = model.coef_.shape[1]


def get_model_parameters(model: LogisticRegression) -> list[np.ndarray]:
    """Return the model coefficients and intercept for Flower."""
    return [model.coef_.copy(), model.intercept_.copy()]
