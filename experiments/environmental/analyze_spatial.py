
"""Compare site-level bleaching estimates from ReefVision and CoralNet."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "outputs/environmental"


def main():
    predictions = pd.read_csv(DATA_ROOT / "site_bleaching_predictions.csv")
    conditions = pd.read_csv(DATA_ROOT / "test_site_conditions.csv")

    # merge bleaching estimates with satellite conditions
    df = predictions.merge(
        conditions[["site", "date", "latitude", "longitude", "sst", "dhw"]],
        on=["site", "date"],
        how="left",
        validate="one_to_one"
    )

    df.to_csv(DATA_ROOT / "spatial_analysis.csv", index=False)

    # compare model estimates against human annotations
    print("BLEACHING PREVALENCE ESTIMATION")
    for model in ["reefvision", "coralnet"]:
        valid = df.dropna(subset=["human_prevalence", f"{model}_prevalence"])
        errors = valid[f"{model}_prevalence"] - valid["human_prevalence"]

        print(f"\n{model.upper()}")
        print(f"Sites: {len(valid)}")
        print(f"MAE: {errors.abs().mean():.4f}")
        print(f"Bias: {errors.mean():+.4f}")
        print(f"RMSE: {np.sqrt(np.mean(errors ** 2)):.4f}")

    # assess observed association between bleaching and thermal stress
    valid = df.dropna(subset=["human_prevalence", "dhw"])
    print("\nBLEACHING VS. THERMAL STRESS")
    print(f"Sites with both measurements: {len(valid)}")

    for source in ["human", "reefvision", "coralnet"]:
        sample = valid.dropna(subset=[f"{source}_prevalence"])
        rho = sample["dhw"].corr(sample[f"{source}_prevalence"], method="spearman")
        print(f"{source.capitalize()} Spearman correlation with DHW: {rho:.3f}")

    print(f"\nSaved: {DATA_ROOT / 'spatial_analysis.csv'}")


if __name__ == "__main__":
    main()
