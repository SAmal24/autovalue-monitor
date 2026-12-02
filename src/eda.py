import pandas as pd

from data_loader import load_data


df = load_data()

# 1. Numerical statistics
print("\n========== NUMERICAL STATISTICS ==========")

numerical_columns = [
    "year",
    "condition",
    "odometer",
    "mmr",
    "sellingprice"
]

print(df[numerical_columns].describe().round(2).to_string())


# 2. Categorical variables
print("\n========== CATEGORICAL VARIABLES ==========")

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

print(df[categorical_columns].nunique())


# 3. Most frequent manufacturers
print("\n========== TOP 10 MANUFACTURERS ==========")

print(df["make"].value_counts().head(10))


# 4. Transmission distribution
print("\n========== TRANSMISSION ==========")

print(df["transmission"].value_counts(dropna=False))


# 5. Sales date conversion
print("\n========== TEMPORAL ANALYSIS ==========")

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

print("First sale:", df["sale_date"].min())
print("Last sale:", df["sale_date"].max())
print("Invalid or missing dates:", df["sale_date"].isna().sum())

print("\nSales per month:")

print(
    df.groupby(df["sale_date"].dt.strftime("%Y-%m"))
    .size()
    .sort_index()
)


# 6. Potential anomalies
print("\n========== POTENTIAL ANOMALIES ==========")

print(
    "Zero or negative prices:",
    (df["sellingprice"] <= 0).sum()
)

print(
    "Negative mileage:",
    (df["odometer"] < 0).sum()
)

print(
    "Zero mileage:",
    (df["odometer"] == 0).sum()
)

print(
    "Model year after sale year:",
    (df["year"] > df["sale_date"].dt.year).sum()
)

print(
    "Repeated VIN entries:",
    df["vin"].dropna().duplicated().sum()
)


# 7. Missing target and date
print("\n========== INVALID TARGET OR DATE ==========")

invalid_rows = (
    df["sellingprice"].isna()
    | df["sale_date"].isna()
)

print("Affected rows:", invalid_rows.sum())