"""Produce summary statistics and sparsity report for the dataset."""
import pandas as pd
import numpy as np


def summarize_data(df: pd.DataFrame) -> dict:
    """Generate summary statistics for a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Input data.

    Returns
    -------
    dict
        Dictionary with keys: shape, dtypes_counts, missing_pct,
        zero_pct, target_stats (if 'target' column exists).
    """
    summary = {}
    summary["shape"] = df.shape
    summary["dtypes_counts"] = df.dtypes.value_counts().to_dict()
    summary["missing_pct"] = (df.isnull().sum().sum() / df.size) * 100
    summary["zero_pct"] = ((df.select_dtypes(include=[np.number]) == 0).sum().sum()
                           / df.select_dtypes(include=[np.number]).size) * 100

    if "target" in df.columns:
        summary["target_stats"] = df["target"].describe().to_dict()
        summary["target_log_stats"] = np.log1p(df["target"]).describe().to_dict()

    print("=== Data Summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    return summary


if __name__ == "__main__":
    df = pd.read_csv("/home/qxc19/projects/MAS/data/train.csv")
    summarize_data(df)
