"""Check that there are no missing values in the preprocessed data."""
import pandas as pd


def check_no_missing(df: pd.DataFrame) -> bool:
    """Return True if the DataFrame has no null values.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    bool
    """
    n_missing = df.isnull().sum().sum()
    passed = n_missing == 0
    status = "PASS" if passed else "FAIL"
    print(f"Missing values check: {n_missing} missing => {status}")
    return passed
