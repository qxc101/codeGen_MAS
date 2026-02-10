"""Load the training CSV into a pandas DataFrame."""
import pandas as pd


def load_train_data(train_path: str) -> pd.DataFrame:
    """Read the training CSV file and return a DataFrame.

    Parameters
    ----------
    train_path : str
        File path to the training CSV.

    Returns
    -------
    pd.DataFrame
        Training data with ID, target, and feature columns.
    """
    df = pd.read_csv(train_path)
    print(f"Loaded training data: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


if __name__ == "__main__":
    df = load_train_data("/home/qxc19/projects/MAS/data/train.csv")
    print(df.head())
