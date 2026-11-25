#!/usr/bin/env python3

from pathlib import Path
import pandas as pd


PROJECT_FOLDER = Path(
    "/Users/harishrajap/Documents/TakeYouForward/"
    "Landslide-predication-stage2/landslde_project"
)

INPUT_FILE = (
    PROJECT_FOLDER
    / "data/rainfall/processed/NER_daily_rainfall.csv"
)

OUTPUT_FILE = (
    PROJECT_FOLDER
    / "data/rainfall/processed/NER_rainfall_features.csv"
)


def main():

    print("=" * 60)
    print("RAINFALL FEATURE ENGINEERING")
    print("=" * 60)

    print("\nReading rainfall data...")

    df = pd.read_csv(
        INPUT_FILE,
        parse_dates=["date"]
    )

    df = df.sort_values("date").reset_index(drop=True)

    print(f"Input records: {len(df)}")

    # Daily rainfall
    df["rainfall_daily"] = df["rainfall_mean"]

    # Rolling rainfall totals
    df["rainfall_3day"] = (
        df["rainfall_mean"]
        .rolling(window=3, min_periods=1)
        .sum()
    )

    df["rainfall_7day"] = (
        df["rainfall_mean"]
        .rolling(window=7, min_periods=1)
        .sum()
    )

    df["rainfall_15day"] = (
        df["rainfall_mean"]
        .rolling(window=15, min_periods=1)
        .sum()
    )

    df["rainfall_30day"] = (
        df["rainfall_mean"]
        .rolling(window=30, min_periods=1)
        .sum()
    )

    # Rolling maximum rainfall
    df["rainfall_max_3day"] = (
        df["rainfall_mean"]
        .rolling(window=3, min_periods=1)
        .max()
    )

    df["rainfall_max_7day"] = (
        df["rainfall_mean"]
        .rolling(window=7, min_periods=1)
        .max()
    )

    df["rainfall_max_30day"] = (
        df["rainfall_mean"]
        .rolling(window=30, min_periods=1)
        .max()
    )

    # Rainfall intensity using the maximum grid-cell value
    df["rainfall_intensity"] = df["rainfall_max"]

    # Simple wet/dry indicator
    df["rainfall_event"] = (
        df["rainfall_mean"] > 10
    ).astype(int)

    # Number of rainy days in the previous 7 days
    df["rainy_days_7day"] = (
        df["rainfall_event"]
        .rolling(window=7, min_periods=1)
        .sum()
    )

    # Remove unnecessary source filename column
    df = df.drop(
        columns=["source_file"]
    )

    # Save engineered dataset
    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n" + "=" * 60)
    print("RAINFALL FEATURE ENGINEERING COMPLETE")
    print("=" * 60)

    print(f"Output records: {len(df)}")
    print(f"Output columns: {len(df.columns)}")
    print(f"Output file: {OUTPUT_FILE}")

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst five records:")
    print(df.head())


if __name__ == "__main__":
    main()