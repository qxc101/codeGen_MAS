"""Check that predictions array length matches test set length."""
import numpy as np
import pandas as pd


def check_predictions_shape(predictions: np.ndarray, test_df: pd.DataFrame) -> bool:
    """Return True if predictions length equals number of test rows.

    Parameters
    ----------
    predictions : np.ndarray
    test_df : pd.DataFrame

    Returns
    -------
    bool
    """
    passed = len(predictions) == len(test_df)
    status = "PASS" if passed else "FAIL"
    print(f"Predictions shape check: {len(predictions)} vs {len(test_df)} => {status}")
    return passed
