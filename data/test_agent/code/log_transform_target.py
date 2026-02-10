"""Apply log1p transformation to the target column."""
import pandas as pd
import numpy as np


def log_transform_target(df: pd.DataFrame, target_col: str = "target") -> pd.DataFrame:
    """Apply np.log1p to the target column to reduce skew.

    Parameters
    ----------
    df : pd.DataFrame
        Training DataFrame containing the target column.
    target_col : str
        Name of the target column.

    Returns
    -------
    pd.DataFrame
        DataFrame with the target column log-transformed.
    """
    df = df.copy()
    df[target_col] = np.log1p(df[target_col])
    print(f"Applied log1p to '{target_col}'. "
          f"New range: [{df[target_col].min():.4f}, {df[target_col].max():.4f}]")
    return df
