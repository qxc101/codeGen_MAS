"""Remove duplicate columns (columns with identical values)."""
import pandas as pd
import numpy as np
from typing import List, Tuple


def remove_duplicate_columns(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    exclude_cols: List[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Drop columns whose values are duplicated by another column.

    Parameters
    ----------
    train_df : pd.DataFrame
    test_df : pd.DataFrame
    exclude_cols : list[str] or None
        Columns to never drop.

    Returns
    -------
    tuple
        (filtered_train, filtered_test, dropped_columns)
    """
    if exclude_cols is None:
        exclude_cols = ["ID", "target"]
    feature_cols = [c for c in train_df.columns if c not in exclude_cols]
    seen_hashes = {}
    duplicates = []
    for col in feature_cols:
        col_hash = hash(train_df[col].values.tobytes())
        if col_hash in seen_hashes:
            duplicates.append(col)
        else:
            seen_hashes[col_hash] = col
    keep = [c for c in train_df.columns if c not in duplicates]
    test_keep = [c for c in keep if c in test_df.columns]
    print(f"Removed {len(duplicates)} duplicate columns")
    return train_df[keep], test_df[test_keep], duplicates
