
"""Inspect NOAA test observations for environmental analysis."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
INDEX_PATH = ROOT / "data/processed/coralnet/packaged/patch_index.csv"


def main():
    df = pd.read_csv(INDEX_PATH)
    test = df[df["split"] == "test"].copy()

    test["date"] = pd.to_datetime(test["date"], errors="coerce")
    test["is_healthy"] = (test["class"] == "healthy").astype(int)
    test["is_bleached"] = (test["class"] == "bleached").astype(int)

    print(f"Test annotations: {len(test):,}")
    print(f"Photographs: {test['image'].nunique():,}")
    print(f"Sites: {test['site'].nunique():,}")
    print(f"Date range: {test['date'].min()} to {test['date'].max()}")
    print(f"Missing dates: {test['date'].isna().sum():,}")
    print(f"Missing coordinates: {test[['latitude', 'longitude']].isna().any(axis=1).sum():,}")

    print("\nObservations by year:")
    print(test["date"].dt.year.value_counts(dropna=False).sort_index())

    print("\nClass distribution:")
    print(test["class"].value_counts())

    # aggregate annotations at the site/date level
    observations = test.groupby(["site", "date"], dropna=False).agg(
        photographs=("image", "nunique"),
        annotations=("class", "size"),
        healthy=("is_healthy", "sum"),
        bleached=("is_bleached", "sum"),
        latitude=("latitude", "median"),
        longitude=("longitude", "median")
    ).reset_index()

    observations["coral_points"] = observations["healthy"] + observations["bleached"]
    observations["bleaching_prevalence"] = (observations["bleached"] / observations["coral_points"].replace(0, float("nan")))

    print("\nSite/date observations:", len(observations))
    print("Observations with >= 10 coral points:", (observations["coral_points"] >= 10).sum())
    print("Observations with >= 30 coral points:", (observations["coral_points"] >= 30).sum())

    print("\nBleaching prevalence summary:")
    print(observations["bleaching_prevalence"].describe())

    print("\nSample observations:")
    print(observations.head(15).to_string(index=False))

    output = ROOT / "outputs/environmental"
    output.mkdir(parents=True, exist_ok=True)
    observations.to_csv(output / "test_site_observations.csv", index=False)

    print(f"\nSaved: {output / 'test_site_observations.csv'}")


if __name__ == "__main__":
    main()
