"""Train a Ridge regression baseline model."""
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from typing import Tuple


def train_ridge_baseline(
    train_df: pd.DataFrame,
    feature_cols: list,
    target_col: str = "target",
    alpha: float = 1.0,
    n_splits: int = 5,
    random_state: int = 42,
) -> Tuple[object, np.ndarray, float]:
    """Train a Ridge regression model with K-Fold cross-validation.

    Parameters
    ----------
    train_df : pd.DataFrame
    feature_cols : list
        Column names to use as features.
    target_col : str
    alpha : float
        Ridge regularization parameter.
    n_splits : int
        Number of CV folds.
    random_state : int

    Returns
    -------
    tuple
        (trained_model, oof_predictions, mean_rmsle)
    """
    X = train_df[feature_cols].values
    y = train_df[target_col].values  # should already be log-transformed

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_preds = np.zeros(len(y))
    rmsle_scores = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        model = Ridge(alpha=alpha)
        model.fit(X_tr, y_tr)
        preds = model.predict(X_val)
        oof_preds[val_idx] = preds

        # RMSLE on this fold (target is already log-transformed, so RMSE ≈ RMSLE)
        fold_rmsle = np.sqrt(np.mean((preds - y_val) ** 2))
        rmsle_scores.append(fold_rmsle)
        print(f"  Fold {fold+1}: RMSLE = {fold_rmsle:.6f}")

    mean_rmsle = np.mean(rmsle_scores)
    print(f"Ridge Baseline — Mean CV RMSLE: {mean_rmsle:.6f}")

    # Refit on full data
    final_model = Ridge(alpha=alpha)
    final_model.fit(X, y)
    return final_model, oof_preds, mean_rmsle
