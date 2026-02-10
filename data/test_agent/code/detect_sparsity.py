"""Detect highly sparse columns and report sparsity statistics."""
import pandas as pd
import numpy as np
from typing import List, Tuple


def detect_sparsity(df: pd.DataFrame, threshold: float = 0.99) -> Tuple[List[str], dict]:
    """Identify columns where the fraction of zeros exceeds a threshold.

    Parameters
    ----------
    df : pd.DataFrame
        Input data (numeric columns only are checked).
    threshold : float
        Fraction of zeros above which a column is considered highly sparse.

    Returns
    -------
    tuple of (list[str], dict)
        List of highly-sparse column names and sparsity statistics dict.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    zero_frac = (df[numeric_cols] == 0).mean()
    sparse_cols = zero_frac[zero_frac >= threshold].index.tolist()
    stats = {
        "total_numeric_cols": len(numeric_cols),
        "sparse_cols_count": len(sparse_cols),
        "threshold": threshold,
        "mean_zero_frac": float(zero_frac.mean()),
    }
    print(f"Sparsity: {len(sparse_cols)}/{len(numeric_cols)} columns have >= {threshold*100:.0f}% zeros")
    return sparse_cols, stats
