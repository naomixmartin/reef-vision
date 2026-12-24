
"""Investigate the relationship between HotSpot episodes and bleaching prevalence."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "outputs/environmental"
FEATURE = "hotspot_episodes_ge1_90d"
SOURCES = ["human", "reefvision", "coralnet"]


def correlation(df, source="human"):
    """Calculate Spearman correlation for one bleaching label source."""
    if df[FEATURE].nunique() < 2 or df[f"{source}_prevalence"].nunique() < 2:
        return np.nan
    return float(spearmanr(df[FEATURE], df[f"{source}_prevalence"]).statistic)


def main():
    features = pd.read_csv(DATA_ROOT / "site_thermal_features.csv")
    predictions = pd.read_csv(DATA_ROOT / "site_bleaching_predictions.csv")
    df = predictions.merge(features, on=["site", "date"], validate="one_to_one")

    df = df[
        (pd.to_datetime(df["date"]).dt.year == 2019)
        & (df["human_coral_points"] >= 30)
    ].copy()

    df["island"] = df["site"].str.split("-").str[0]

    print(f"SITES: {len(df)}")
    print("\nEpisode counts and bleaching:")
    print(df[[
        "site", "island", "human_coral_points", FEATURE,
        "human_prevalence", "reefvision_prevalence", "coralnet_prevalence"
    ]].sort_values(FEATURE).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\nSPEARMAN CORRELATIONS")
    for source in SOURCES:
        print(f"{source}: {correlation(df, source):+.3f}")

    print("\nLEAVE-ONE-SITE-OUT (HUMAN)")
    results = []

    for site in df["site"]:
        remaining = df[df["site"] != site]
        rho = correlation(remaining)
        results.append({"excluded_site": site, "rho": rho})
        print(f"Exclude {site:12s}: rho={rho:+.3f}")

    valid = [item["rho"] for item in results if np.isfinite(item["rho"])]
    print(f"\nLeave-one-out range: {min(valid):+.3f} to {max(valid):+.3f}")

    print("\nWITHIN-ISLAND CORRELATIONS")
    for island, group in df.groupby("island"):
        if len(group) >= 3:
            print(f"{island}: n={len(group)}, rho={correlation(group):+.3f}")

    # plot actual observations and label each site
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharex=True, sharey=True)

    for ax, source in zip(axes, SOURCES):
        ax.scatter(
            df[FEATURE], df[f"{source}_prevalence"],
            s=20 + 2 * df["human_coral_points"], alpha=0.7,
            edgecolors="black", linewidths=0.5
        )

        for site in df.itertuples():
            ax.annotate(
                site.site,
                (getattr(site, FEATURE), getattr(site, f"{source}_prevalence")),
                xytext=(4, 4), textcoords="offset points", fontsize=7
            )

        ax.set(
            title=f"{source.capitalize()} (rho={correlation(df, source):+.3f})",
            xlabel="HotSpot episodes ≥1°C (90 days)",
            ylim=(-0.05, 1.05)
        )
        ax.grid(alpha=0.2)

    axes[0].set_ylabel("Bleaching prevalence")
    fig.suptitle("HotSpot episodes and bleaching prevalence (2019, ≥30 coral points)")
    fig.tight_layout()

    output = DATA_ROOT / "figures/hotspot_episodes.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)

    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
