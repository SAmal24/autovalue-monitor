from pathlib import Path

import pandas as pd


DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "raw"
    / "car_prices.csv"
)


def load_data():
    """Load the vehicle sales dataset."""
    return pd.read_csv(DATA_PATH)


if __name__ == "__main__":
    df = load_data()

    print("Dataset loaded successfully!")

    print("\nDataset shape:")
    print(df.shape)

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nFirst five rows:")
    print(df.head())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nMissing values (%):")
    print((df.isnull().mean() * 100).round(2))

    print("\nDuplicate rows:")
    print(df.duplicated().sum())