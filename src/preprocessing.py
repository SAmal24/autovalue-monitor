from pathlib import Path

import pandas as pd

from data_loader import load_data


OUTPUT_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "processed"
    / "car_prices_cleaned.csv"
)


def clean_data(df):
    df = df.copy()

    initial_rows = len(df)

    # 1. Convert sale dates

    date_strings = df["saledate"].str.replace(
        r"\s+\([^)]*\)$",
        "",
        regex=True
    )

    df["sale_date"] = pd.to_datetime(
        date_strings,
        format="%a %b %d %Y %H:%M:%S GMT%z",
        errors="coerce",
        utc=True
    )

    print("Invalid dates:", df["sale_date"].isna().sum())

    # 2. Remove invalid targets and dates

    df = df.dropna(
        subset=["sellingprice", "sale_date"]
    ).copy()

    df = df[df["sellingprice"] > 0].copy()

    # 3. Normalize categorical variables

    categorical_columns = [
        "make",
        "model",
        "trim",
        "body",
        "transmission",
        "state",
        "color",
        "interior",
        "seller"
    ]

    for column in categorical_columns:

        df[column] = (
            df[column]
            .str.strip()
            .str.lower()
            .replace("", pd.NA)
        )

    # 4. Correct invalid transmission categories

    valid_transmissions = ["automatic", "manual"]

    invalid_transmission = (
        df["transmission"].notna()
        & ~df["transmission"].isin(valid_transmissions)
    )

    print(
        "Invalid transmissions:",
        invalid_transmission.sum()
    )

    df.loc[
        invalid_transmission,
        "transmission"
    ] = pd.NA

    # 5. Normalize vehicle identifiers

    df["vin"] = (
        df["vin"]
        .str.strip()
        .str.upper()
        .replace("", pd.NA)
    )

    # 6. Remove exact duplicates after normalization

    df = df.drop_duplicates()

    # 7. Cleaning summary

    print("\n========== CLEANING SUMMARY ==========")

    print("Initial rows:", initial_rows)
    print("Final rows:", len(df))
    print("Removed rows:", initial_rows - len(df))

    print(
        "Retention rate:",
        round(len(df) / initial_rows * 100, 4),
        "%"
    )

    return df.reset_index(drop=True)


def audit_anomalies(df):

    print("\n========== LOW SELLING PRICES ==========")

    print("Prices <= 1:", (df["sellingprice"] <= 1).sum())
    print("Prices <= 100:", (df["sellingprice"] <= 100).sum())

    print(
        df.nsmallest(10, "sellingprice")[
            ["make", "model", "year", "condition",
             "odometer", "mmr", "sellingprice"]
        ].to_string(index=False)
    )

    print("\n========== HIGH MILEAGE ==========")

    print(
        "Mileage equal to 999999:",
        (df["odometer"] == 999999).sum()
    )

    print(
        "Mileage above 500000:",
        (df["odometer"] > 500000).sum()
    )

    print(
        df.nlargest(10, "odometer")[
            ["make", "model", "year",
             "odometer", "sellingprice"]
        ].to_string(index=False)
    )

    print("\n========== VEHICLE AGE CHECK ==========")

    year_difference = df["sale_date"].dt.year - df["year"]

    print("Age equal to -1:", (year_difference == -1).sum())
    print("Age below -1:", (year_difference < -1).sum())

    print("\n========== REPEATED VEHICLES ==========")

    valid_vins = df.dropna(subset=["vin"])

    print(
        "Repeated VIN entries:",
        valid_vins["vin"].duplicated().sum()
    )

    print(
        "Repeated VIN and sale date:",
        valid_vins.duplicated(
            subset=["vin", "sale_date"]
        ).sum()
    )

    print("\n========== MISSING VALUES AFTER CLEANING ==========")

    print(
        (df.isna().mean() * 100)
        .round(2)
        .to_string()
    )


if __name__ == "__main__":

    df = load_data()

    cleaned_df = clean_data(df)

    audit_anomalies(cleaned_df)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    cleaned_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nCleaned dataset saved to:")
    print(OUTPUT_PATH)

    print("\nFinal dataset shape:")
    print(cleaned_df.shape)