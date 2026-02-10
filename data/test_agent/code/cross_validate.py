"""Generic K-Fold cross-validation driver."""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from typing import Callable, Tuple


def cross_validate(
    train_df: pd.DataFrame,
    feature_cols: list,
    target_col: str,
    model_factory: Callable,
    n_splits: int = 5,
    random_state: int = 42,
) -> Tuple[np.ndarray, list, float]:
    """Run K-Fold CV with any model factory.

    Parameters
    ----------
    train_df : pd.DataFrame
    feature_cols : list
    target_col : str
    model_factory : callable
        Function that returns a fresh model instance.
    n_splits : int
    random_state : int

    Returns
    -------
    tuple
        (oof_predictions, per_fold_rmsle_scores, mean_rmsle)
    """
    X = train_df[feature_cols].values
    y = train_df[target_col].values

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_preds = np.zeros(len(y))
    scores = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
        model = model_factory()
        model.fit(X[train_idx], y[train_idx])
        preds = model.predict(X[val_idx])
        oof_preds[val_idx] = preds
        fold_rmsle = np.sqrt(np.mean((preds - y[val_idx]) ** 2))
        scores.append(fold_rmsle)
        print(f"  Fold {fold+1}: RMSLE = {fold_rmsle:.6f}")

    mean_score = float(np.mean(scores))
    print(f"  Mean CV RMSLE: {mean_score:.6f}")
    return oof_preds, scores, mean_score
