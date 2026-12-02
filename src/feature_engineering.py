from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = ROOT / "data/processed/car_prices_cleaned.csv"
OUTPUT_DIR = ROOT / "data/processed"


def load_cleaned_data():
    df = pd.read_csv(INPUT_PATH)

    df["sale_date"] = pd.to_datetime(
        df["sale_date"],
        utc=True,
        errors="raise"
    )

    return df


def create_features(df):
    df = df.copy()

    # 1. Vehicle age
    year_difference = df["sale_date"].dt.year - df["year"]

    df["vehicle_age"] = year_difference.clip(lower=0)

    # 2. Next model year indicator
    df["is_next_model_year"] = (
        year_difference == -1
    ).astype(int)

    # 3. Suspicious mileage
    df["odometer_suspect"] = (
        df["odometer"] == 999999
    ).astype(int)

    df.loc[
        df["odometer_suspect"] == 1,
        "odometer"
    ] = np.nan

    # 4. Missing mileage indicator
    df["odometer_missing"] = (
        df["odometer"].isna()
    ).astype(int)

    # 5. Missing condition indicator
    df["condition_missing"] = (
        df["condition"].isna()
    ).astype(int)

    return df


def temporal_split(df):
    train_start = pd.Timestamp("2014-12-01", tz="UTC")
    validation_start = pd.Timestamp("2015-03-01", tz="UTC")
    test_start = pd.Timestamp("2015-04-01", tz="UTC")

    train = df[
        (df["sale_date"] >= train_start)
        & (df["sale_date"] < validation_start)
    ].copy()

    validation = df[
        (df["sale_date"] >= validation_start)
        & (df["sale_date"] < test_start)
    ].copy()

    test = df[
        df["sale_date"] >= test_start
    ].copy()

    historical = df[
        df["sale_date"] < train_start
    ].copy()

    # Verify chronological separation
    assert train["sale_date"].max() < validation["sale_date"].min()

    assert validation["sale_date"].max() < test["sale_date"].min()

    assert (
        len(train)
        + len(validation)
        + len(test)
        + len(historical)
        == len(df)
    )

    return train, validation, test, historical


def print_split_summary(name, df):
    print(f"\n========== {name} ==========")

    print("Number of rows:", len(df))
    print("First transaction:", df["sale_date"].min())
    print("Last transaction:", df["sale_date"].max())


def audit_vehicle_overlap(train, validation, test):
    train_vins = set(train["vin"].dropna())
    validation_vins = set(validation["vin"].dropna())
    test_vins = set(test["vin"].dropna())

    print("\n========== VIN OVERLAP ==========")

    print(
        "Train / Validation:",
        len(train_vins & validation_vins)
    )

    print(
        "Train / Test:",
        len(train_vins & test_vins)
    )

    print(
        "Validation / Test:",
        len(validation_vins & test_vins)
    )


if __name__ == "__main__":

    df = load_cleaned_data()
    df = create_features(df)

    print("========== FEATURE ENGINEERING ==========")

    print("Dataset shape:", df.shape)

    print("\nVehicle age statistics:")
    print(df["vehicle_age"].describe().round(2))

    print(
        "\nSuspicious mileage:",
        df["odometer_suspect"].sum()
    )

    print(
        "Missing mileage:",
        df["odometer_missing"].sum()
    )

    print(
        "Missing condition:",
        df["condition_missing"].sum()
    )

    print(
        "Next model year vehicles:",
        df["is_next_model_year"].sum()
    )

    train, validation, test, historical = temporal_split(df)

    datasets = {
        "train": train,
        "validation": validation,
        "test": test,
        "historical": historical
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for name, dataset in datasets.items():

        print_split_summary(name.upper(), dataset)

        dataset.to_csv(
            OUTPUT_DIR / f"{name}.csv",
            index=False
        )

    audit_vehicle_overlap(train, validation, test)

    print("\nFeature engineering completed successfully!")