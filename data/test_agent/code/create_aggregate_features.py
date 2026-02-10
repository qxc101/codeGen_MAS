"""Create row-level aggregate features (sum, mean, std, count non-zero, etc.)."""
import pandas as pd
import numpy as np
from typing import List, Tuple


def create_aggregate_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    exclude_cols: List[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Add row-level statistical aggregation features.

    Parameters
    ----------
    train_df : pd.DataFrame
    test_df : pd.DataFrame
    exclude_cols : list[str] or None
        Columns to exclude from aggregation (e.g. ID, target).

    Returns
    -------
    tuple
        (train_with_agg, test_with_agg)
    """
    if exclude_cols is None:
        exclude_cols = ["ID", "target"]

    train_df = train_df.copy()
    test_df = test_df.copy()

    for df in [train_df, test_df]:
        feat_cols = [c for c in df.columns if c not in exclude_cols]
        vals = df[feat_cols].values.astype(np.float64)
        df["agg_sum"] = vals.sum(axis=1)
        df["agg_mean"] = vals.mean(axis=1)
        df["agg_std"] = vals.std(axis=1)
        df["agg_min"] = vals.min(axis=1)
        df["agg_max"] = vals.max(axis=1)
        df["agg_median"] = np.median(vals, axis=1)
        df["agg_nonzero_count"] = (vals != 0).sum(axis=1)
        df["agg_skew"] = pd.DataFrame(vals).apply(lambda r: r.skew(), axis=1).values
        df["agg_kurtosis"] = pd.DataFrame(vals).apply(lambda r: r.kurtosis(), axis=1).values

    n_new = 9
    print(f"Added {n_new} aggregate features to train and test")
    return train_df, test_df
