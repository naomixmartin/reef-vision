
"""Evaluate site-level bleaching estimates and thermal-stress associations."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "outputs/environmental"


def analyze(df, label):
    """Compare model prevalence estimates and DHW correlations."""
    print(f"\n{'=' * 55}\n{label}\n{'=' * 55}")
    print(f"Sites: {len(df)}")

    for model in ["reefvision", "coralnet"]:
        valid = df.dropna(subset=["human_prevalence", f"{model}_prevalence"])
        error = valid[f"{model}_prevalence"] - valid["human_prevalence"]

        print(f"\n{model.upper()} PREVALENCE ESTIMATION")
        print(f"MAE: {error.abs().mean():.4f}")
        print(f"Bias: {error.mean():+.4f}")
        print(f"RMSE: {np.sqrt(np.mean(error ** 2)):.4f}")

    print("\nDHW CORRELATIONS")
    for source in ["human", "reefvision", "coralnet"]:
        valid = df.dropna(subset=["dhw", f"{source}_prevalence"])
        rho = valid["dhw"].corr(valid[f"{source}_prevalence"], method="spearman")
        print(f"{source.capitalize()}: rho={rho:.3f} (n={len(valid)})")


def main():
    predictions = pd.read_csv(DATA_ROOT / "site_bleaching_predictions.csv")
    conditions = pd.read_csv(DATA_ROOT / "test_site_conditions_filled.csv")

    df = predictions.merge(
        conditions[["site", "date", "latitude", "longitude", "sst", "dhw", "substituted", "grid_distance_km"]],
        on=["site", "date"],
        how="left",
        validate="one_to_one"
    )

    # focus on the primary 2019 survey
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["date"].dt.year == 2019].copy()
    df["substituted"] = df["substituted"].fillna(False).astype(bool)

    df.to_csv(DATA_ROOT / "spatial_analysis_2019.csv", index=False)

    analyze(df, "ALL 2019 SITES")
    analyze(df[~df["substituted"]], "WITHOUT SUBSTITUTED SITES")
    analyze(df[df["human_coral_points"] >= 10], "SITES WITH >= 10 CORAL POINTS")
    analyze(df[df["human_coral_points"] >= 30], "SITES WITH >= 30 CORAL POINTS")

    print(f"\nSaved: {DATA_ROOT / 'spatial_analysis_2019.csv'}")


if __name__ == "__main__":
    main()
