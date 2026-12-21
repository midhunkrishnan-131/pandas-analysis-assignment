"""
Pandas analysis assignment: EDA, vectorisation, groupby, merge, warnings, timing.

Dataset: UCI Adult / Census Income data (32,561 rows in adult.data).
Source: https://archive.ics.uci.edu/dataset/2/adult

Install:
    python -m pip install pandas numpy

Run:
    python analysis.py

Internet is needed the first time to download the dataset. If adult.data is
already in this folder, the script uses the local file instead.
"""

from pathlib import Path
import time
import warnings
import urllib.request

import numpy as np
import pandas as pd


DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
)
DATA_FILE = Path(__file__).with_name("adult.data")

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country",
    "income",
]


def load_dataset():
    """Load the real UCI Adult dataset; convert '?' markers to missing values."""
    if not DATA_FILE.exists():
        print("Downloading the UCI Adult dataset...")
        try:
            urllib.request.urlretrieve(DATA_URL, DATA_FILE)
        except Exception as exc:
            raise RuntimeError(
                "Could not download adult.data. Check your internet connection "
                "or download it from the UCI Adult dataset page and save it "
                "beside analysis.py as adult.data."
            ) from exc

    frame = pd.read_csv(
        DATA_FILE,
        header=None,
        names=COLUMNS,
        na_values="?",
        skipinitialspace=True,
    )

    # Clean whitespace in text columns without row-wise apply.
    for column in frame.select_dtypes(include="object").columns:
        frame[column] = frame[column].str.strip()

    return frame


def main():
    df = load_dataset()

    print("=" * 76)
    print("PART A — FIRST CONTACT")
    print("=" * 76)

    print("\n1) df.shape")
    print(df.shape)
    print(
        "What it tells us (1/2): shape reports the number of rows and columns, "
        "confirming the dataset's overall size."
    )
    print(
        "What it tells us (2/2): this dataset has 32,561 records and 15 columns, "
        "so it comfortably exceeds the 1,000-row requirement."
    )

    print("\n2) df.info()")
    df.info()
    print(
        "What it tells us (1/2): info lists each column's data type and "
        "non-null count, helping spot missing values and type problems."
    )
    print(
        "What it tells us (2/2): the dataset mixes numeric and categorical "
        "columns, so numeric calculations and category cleaning need different approaches."
    )

    print("\n3) df.describe(include='all').T")
    print(df.describe(include="all").T)
    print(
        "What it tells us (1/2): describe summarises numeric distributions with "
        "statistics such as mean, standard deviation, minimum, and quartiles."
    )
    print(
        "What it tells us (2/2): with include='all', it also summarises "
        "categorical columns, helping identify common values and suspicious ranges."
    )

    print("\n4) df.isnull().sum()")
    print(df.isnull().sum().sort_values(ascending=False))
    print(
        "What it tells us (1/2): isnull().sum() counts missing entries in each "
        "column after '?' markers have been converted to NaN."
    )
    print(
        "What it tells us (2/2): workclass, occupation, and native_country "
        "contain missing values that may need handling before analysis."
    )

    print("\n5) df['workclass'].value_counts(dropna=False)")
    print(df["workclass"].value_counts(dropna=False))
    print(
        "What it tells us (1/2): value_counts shows how frequently each "
        "workclass category occurs, including missing entries."
    )
    print(
        "What it tells us (2/2): the category counts reveal whether the data "
        "is imbalanced and how much missing workclass data remains."
    )

    print("\n" + "=" * 76)
    print("PART B — FEATURES, AGGREGATION, AND MERGE")
    print("=" * 76)

    # 1) Vectorised arithmetic: difference between two existing numeric columns.
    df["net_capital"] = df["capital_gain"] - df["capital_loss"]

    # 2) Category label using np.where.
    df["age_group"] = np.where(df["age"] >= 40, "40_plus", "under_40")

    # 3) Group average repeated for each row with transform.
    df["education_avg_hours"] = (
        df.groupby("education")["hours_per_week"].transform("mean")
    )

    print("\nFeature examples:")
    print(df[
        ["age", "capital_gain", "capital_loss", "net_capital",
         "age_group", "education", "hours_per_week", "education_avg_hours"]
    ].head(8).to_string(index=False))

    # 4) One agg() call with named aggregations.
    summary = df.groupby("income", dropna=False).agg(
        count=("hours_per_week", "count"),
        mean_hours=("hours_per_week", "mean"),
        median_hours=("hours_per_week", "median"),
        max_hours=("hours_per_week", "max"),
    )
    print("\nSummary of hours_per_week by income:")
    print(summary)

    # 5) Make a country lookup with unique keys and merge it into the main data.
    df["native_country"] = df["native_country"].fillna("Unknown")
    country_lookup = pd.DataFrame({
        "native_country": df["native_country"].drop_duplicates()
    })
    country_lookup["country_group"] = np.where(
        country_lookup["native_country"].eq("United-States"),
        "United States",
        np.where(
            country_lookup["native_country"].eq("Unknown"),
            "Unknown",
            "Other country",
        ),
    )

    before_merge = len(df)
    merged = df.merge(
        country_lookup,
        on="native_country",
        how="left",
        validate="many_to_one",
    )
    after_merge = len(merged)

    print("\nMerge row counts:")
    print(f"Before merge: {before_merge:,}")
    print(f"After merge:  {after_merge:,}")
    print(
        "Relationship: many-to-one. Many rows in df can share the same "
        "native_country, but country_lookup has only one row per country. "
        "validate='many_to_one' verifies the lookup key is unique; the left "
        "merge keeps all main rows, and the row count should remain unchanged."
    )
    print(merged[["native_country", "country_group"]].head().to_string(index=False))

    print("\n" + "=" * 76)
    print("PART C — SETTINGWITHCOPYWARNING")
    print("=" * 76)

    # Predict-and-verify example from the assignment.
    subset = df[df["age"] > 30]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        subset["senior"] = True

    swc = [
        warning for warning in caught
        if "SettingWithCopyWarning" in warning.category.__name__
    ]
    if swc:
        print("Observed warning:", swc[0].category.__name__)
        print(str(swc[0].message))
    else:
        print(
            "No SettingWithCopyWarning was emitted in this pandas version. "
            "Pandas versions/configurations using legacy view-copy behaviour "
            "commonly emit SettingWithCopyWarning for this assignment; "
            "Copy-on-Write versions may behave differently."
        )

    print(
        "\nWhy: boolean filtering may produce a separate object or a view, so "
        "assignment to subset has ambiguous effects on the original df."
    )

    # Correct method 1: assign directly to the original with .loc.
    df.loc[df["age"] > 30, "senior"] = True
    df.loc[df["age"] <= 30, "senior"] = False
    print("\nCorrect way 1 — update the original DataFrame with .loc:")
    print(df[["age", "senior"]].head().to_string(index=False))

    # Correct method 2: explicitly create an independent subset.
    subset_copy = df.loc[df["age"] > 30].copy()
    subset_copy["senior"] = True
    print("\nCorrect way 2 — make an explicit .copy() before editing:")
    print(subset_copy[["age", "senior"]].head().to_string(index=False))

    print("\n" + "=" * 76)
    print("PART D — ROW-WISE APPLY VS VECTORIZED ARITHMETIC")
    print("=" * 76)

    # The task explicitly asks for apply(axis=1) here, for comparison.
    start = time.perf_counter()
    apply_result = df.apply(
        lambda row: row["capital_gain"] - row["capital_loss"],
        axis=1,
    )
    apply_seconds = time.perf_counter() - start

    start = time.perf_counter()
    vectorised_result = df["capital_gain"] - df["capital_loss"]
    vectorised_seconds = time.perf_counter() - start

    equal_results = np.array_equal(
        apply_result.to_numpy(), vectorised_result.to_numpy()
    )

    print(f"Rows timed: {len(df):,}")
    print(f"apply(axis=1): {apply_seconds:.6f} seconds")
    print(f"Vectorised:    {vectorised_seconds:.6f} seconds")
    if vectorised_seconds > 0:
        print(
            "Ratio (apply / vectorised): "
            f"{apply_seconds / vectorised_seconds:.2f}x"
        )
    else:
        print("Vectorised timing was too small to calculate a ratio.")
    print("Results identical:", equal_results)
    print(
        "Report the actual timings and ratio printed on your computer; "
        "performance varies with hardware and library versions."
    )


if __name__ == "__main__":
    main()
