"""Compute Root Mean Squared Logarithmic Error (RMSLE)."""
import numpy as np


def compute_rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute RMSLE between true and predicted values.

    Parameters
    ----------
    y_true : np.ndarray
        Ground truth values (original scale, non-negative).
    y_pred : np.ndarray
        Predicted values (original scale).

    Returns
    -------
    float
        RMSLE score.
    """
    y_pred = np.maximum(y_pred, 0)  # clamp negatives to 0
    rmsle = np.sqrt(np.mean((np.log1p(y_true) - np.log1p(y_pred)) ** 2))
    print(f"RMSLE = {rmsle:.6f}")
    return rmsle


def compute_rmsle_from_log(y_true_log: np.ndarray, y_pred_log: np.ndarray) -> float:
    """Compute RMSLE when inputs are already log1p-transformed.

    Parameters
    ----------
    y_true_log : np.ndarray
        Log-transformed true values.
    y_pred_log : np.ndarray
        Log-transformed predicted values.

    Returns
    -------
    float
        RMSLE score (equals RMSE of log-space values).
    """
    rmsle = np.sqrt(np.mean((y_true_log - y_pred_log) ** 2))
    print(f"RMSLE (from log) = {rmsle:.6f}")
    return rmsle
