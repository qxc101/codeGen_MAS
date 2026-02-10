"""Handle missing values in train and test DataFrames."""
import pandas as pd
import numpy as np
from typing import Tuple


def handle_missing_values(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    strategy: str = "zero",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Fill missing values using the specified strategy.

    Parameters
    ----------
    train_df : pd.DataFrame
    test_df : pd.DataFrame
    strategy : str
        One of 'zero', 'mean', 'median'.

    Returns
    -------
    tuple
        (train_filled, test_filled)
    """
    numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
    train_missing = train_df[numeric_cols].isnull().sum().sum()
    test_missing = test_df[[c for c in numeric_cols if c in test_df.columns]].isnull().sum().sum()
    print(f"Missing values before fill — train: {train_missing}, test: {test_missing}")

    if strategy == "zero":
        train_df = train_df.fillna(0)
        test_df = test_df.fillna(0)
    elif strategy == "mean":
        means = train_df[numeric_cols].mean()
        train_df[numeric_cols] = train_df[numeric_cols].fillna(means)
        for c in numeric_cols:
            if c in test_df.columns:
                test_df[c] = test_df[c].fillna(means.get(c, 0))
    elif strategy == "median":
        medians = train_df[numeric_cols].median()
        train_df[numeric_cols] = train_df[numeric_cols].fillna(medians)
        for c in numeric_cols:
            if c in test_df.columns:
                test_df[c] = test_df[c].fillna(medians.get(c, 0))
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    print(f"Missing values after fill — train: {train_df.isnull().sum().sum()}, "
          f"test: {test_df.isnull().sum().sum()}")
    return train_df, test_df
