"""Check that RMSLE is below a given threshold."""


def check_rmsle_threshold(rmsle_value: float, threshold: float = 2.0) -> bool:
    """Return True if RMSLE is within acceptable range.

    Parameters
    ----------
    rmsle_value : float
    threshold : float

    Returns
    -------
    bool
    """
    passed = rmsle_value <= threshold
    status = "PASS" if passed else "FAIL"
    print(f"RMSLE check: {rmsle_value:.6f} <= {threshold} => {status}")
    return passed
