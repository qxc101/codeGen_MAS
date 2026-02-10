"""Save predictions to a submission-ready CSV file."""
import pandas as pd
import numpy as np


def save_submission(
    test_df: pd.DataFrame,
    predictions: np.ndarray,
    output_path: str,
    id_col: str = "ID",
    target_col: str = "target",
) -> str:
    """Save predictions alongside IDs to a CSV file.

    Parameters
    ----------
    test_df : pd.DataFrame
        Test DataFrame (must contain id_col).
    predictions : np.ndarray
        Predicted target values.
    output_path : str
        Path to save the CSV.
    id_col : str
    target_col : str

    Returns
    -------
    str
        Path to the saved file.
    """
    submission = pd.DataFrame({
        id_col: test_df[id_col].values,
        target_col: predictions,
    })
    submission.to_csv(output_path, index=False)
    print(f"Submission saved to {output_path} — {len(submission)} rows")
    return output_path
