"""Generate predictions on the test/eval dataset."""
import pandas as pd
import numpy as np
from typing import List


def predict_test(
    models: list,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    inverse_log: bool = True,
) -> np.ndarray:
    """Average predictions from multiple models on the test set.

    Parameters
    ----------
    models : list
        List of trained model objects with a .predict() method.
    test_df : pd.DataFrame
    feature_cols : list[str]
    inverse_log : bool
        Whether to apply np.expm1 to convert from log-space.

    Returns
    -------
    np.ndarray
        Final predictions (original scale if inverse_log=True).
    """
    X_test = test_df[feature_cols].values
    preds_sum = np.zeros(len(test_df))
    for model in models:
        preds_sum += model.predict(X_test)
    preds_avg = preds_sum / len(models)

    if inverse_log:
        preds_avg = np.expm1(preds_avg)
        preds_avg = np.maximum(preds_avg, 0)

    print(f"Generated predictions for {len(test_df)} test samples. "
          f"Mean={preds_avg.mean():.2f}, Std={preds_avg.std():.2f}")
    return preds_avg
