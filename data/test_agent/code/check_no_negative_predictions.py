"""Check that predictions contain no negative values."""
import numpy as np


def check_no_negative_predictions(predictions: np.ndarray) -> bool:
    """Return True if all predictions are non-negative.

    Parameters
    ----------
    predictions : np.ndarray

    Returns
    -------
    bool
    """
    n_neg = int((predictions < 0).sum())
    passed = n_neg == 0
    status = "PASS" if passed else "FAIL"
    print(f"No-negative check: {n_neg} negative values => {status}")
    return passed
