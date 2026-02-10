"""Load the test/eval CSV into a pandas DataFrame."""
import pandas as pd


def load_test_data(test_path: str) -> pd.DataFrame:
    """Read the test CSV file and return a DataFrame.

    Parameters
    ----------
    test_path : str
        File path to the test CSV.

    Returns
    -------
    pd.DataFrame
        Test data with ID and feature columns (no target).
    """
    df = pd.read_csv(test_path)
    print(f"Loaded test data: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


if __name__ == "__main__":
    df = load_test_data("/home/qxc19/projects/MAS/data/test.csv")
    print(df.head())
