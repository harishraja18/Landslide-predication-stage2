from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "landslides"
    / "processed"
    / "NER_training_features_landcover_road.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "landslides"
    / "processed"
    / "NER_training_features_landcover_road_matched.csv"
)


def main():
    df = pd.read_csv(INPUT_FILE)

    positives = df[df["y"] == 1].copy()
    negatives = df[df["y"] == 0].copy()

    rng = np.random.default_rng(42)

    # Match each positive to one negative with similar road distance.
    # Negatives are sampled without replacement.
    available = negatives.copy()
    selected_indices = []

    for _, positive in positives.sort_values("distance_to_road_m").iterrows():
        distances = (
            available["distance_to_road_m"] - positive["distance_to_road_m"]
        ).abs()

        best_index = distances.idxmin()
        selected_indices.append(best_index)

        available = available.drop(index=best_index)

    matched_negatives = negatives.loc[selected_indices].copy()

    result = pd.concat(
        [positives, matched_negatives],
        ignore_index=True,
    )

    result = result.sample(frac=1, random_state=42).reset_index(drop=True)

    result.to_csv(OUTPUT_FILE, index=False)

    print("Matched dataset created.")
    print(f"Output: {OUTPUT_FILE}")
    print(f"Rows: {len(result)}")
    print(f"Positives: {(result['y'] == 1).sum()}")
    print(f"Negatives: {(result['y'] == 0).sum()}")

    print("\nRoad-distance statistics:")
    print(
        result.groupby("y")["distance_to_road_m"]
        .agg(["count", "min", "median", "mean", "max"])
        .to_string()
    )


if __name__ == "__main__":
    main()
