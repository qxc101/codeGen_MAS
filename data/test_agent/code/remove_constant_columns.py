"""Remove constant and quasi-constant columns from train and test."""
import pandas as pd
import numpy as np
from typing import List, Tuple


def remove_constant_columns(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    threshold: float = 0.01,
    exclude_cols: List[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Remove columns with variance below threshold (constant/quasi-constant).

    Parameters
    ----------
    train_df : pd.DataFrame
    test_df : pd.DataFrame
    threshold : float
        Minimum standard deviation to keep a column.
    exclude_cols : list[str] or None
        Columns to never drop (e.g. ID, target).

    Returns
    -------
    tuple
        (filtered_train, filtered_test, dropped_columns)
    """
    if exclude_cols is None:
        exclude_cols = ["ID", "target"]
    feature_cols = [c for c in train_df.columns if c not in exclude_cols]
    stds = train_df[feature_cols].std()
    keep = stds[stds >= threshold].index.tolist()
    dropped = [c for c in feature_cols if c not in keep]
    keep_all = [c for c in exclude_cols if c in train_df.columns] + keep
    test_keep = [c for c in keep_all if c in test_df.columns]
    print(f"Removed {len(dropped)} constant/quasi-constant columns, keeping {len(keep)} features")
    return train_df[keep_all], test_df[test_keep], dropped
