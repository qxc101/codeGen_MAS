"""Check that the submission CSV has the expected columns and row count."""
import pandas as pd


def check_submission_csv(
    csv_path: str,
    expected_rows: int,
    id_col: str = "ID",
    target_col: str = "target",
) -> bool:
    """Validate structure of the submission CSV.

    Parameters
    ----------
    csv_path : str
    expected_rows : int
    id_col : str
    target_col : str

    Returns
    -------
    bool
    """
    df = pd.read_csv(csv_path)
    has_cols = id_col in df.columns and target_col in df.columns
    correct_rows = len(df) == expected_rows
    passed = has_cols and correct_rows
    status = "PASS" if passed else "FAIL"
    print(f"Submission CSV check: cols={has_cols}, rows={len(df)}/{expected_rows} => {status}")
    return passed
