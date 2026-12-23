
"""Analyze spatial relationships between coral bleaching and ocean conditions."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata
from statsmodels.stats.multitest import multipletests


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "outputs/environmental"
FIGURE_ROOT = DATA_ROOT / "figures"
FIGURE_ROOT.mkdir(parents=True, exist_ok=True)

SOURCES = ["human", "reefvision", "coralnet"]
MODELS = ["reefvision", "coralnet"]
RNG = np.random.default_rng(42)
N_BOOTSTRAP = 2000

METADATA = {
    "site", "date", "latitude", "longitude",
    "grid_latitude", "grid_longitude",
    "grid_distance_km", "substituted"
}


def load_data():
    """Join model predictions with NOAA environmental features."""
    predictions = pd.read_csv(DATA_ROOT / "site_bleaching_predictions.csv")
    features = pd.read_csv(DATA_ROOT / "site_thermal_features.csv")

    df = predictions.merge(features, on=["site", "date"], how="inner", validate="one_to_one")

    if len(df) != len(predictions):
        raise ValueError("Some prediction sites are missing environmental features")

    df["date"] = pd.to_datetime(df["date"])
    df["substituted"] = df["substituted"].astype(str).str.lower().eq("true")

    # keep the primary 2019 survey and sites with reference coral observations
    df = df[(df["date"].dt.year == 2019) & (df["human_coral_points"] > 0)].copy()

    if "dhw_days_since_peak" in df:
        df.loc[df["dhw_max_90d"] <= 0, "dhw_days_since_peak"] = np.nan

    feature_columns = [
        col for col in features.columns
        if col not in METADATA
        and "valid_days" not in col
        and "complete_days" not in col
        and pd.api.types.is_numeric_dtype(features[col])
    ]

    df.to_csv(DATA_ROOT / "spatial_analysis_2019.csv", index=False)
    return df, feature_columns


def bootstrap_ci(values, statistic=np.mean):
    """Calculate a site-level bootstrap confidence interval."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) < 2:
        return np.nan, np.nan

    samples = RNG.choice(values, size=(N_BOOTSTRAP, len(values)), replace=True)
    estimates = np.array([statistic(sample) for sample in samples])
    return tuple(np.percentile(estimates, [2.5, 97.5]))


def evaluate_prevalence(df, label):
    """Compare predicted bleaching prevalence against human annotations."""
    records = []

    for model in MODELS:
        sample = df.dropna(subset=["human_prevalence", f"{model}_prevalence"])
        errors = (sample[f"{model}_prevalence"] - sample["human_prevalence"]).to_numpy()
        weights = sample["human_coral_points"].to_numpy(dtype=float)

        if len(errors) == 0:
            continue

        mae = np.mean(np.abs(errors))
        bias = np.mean(errors)
        rmse = np.sqrt(np.mean(errors ** 2))

        ci_low, ci_high = bootstrap_ci(np.abs(errors))

        records.append({
            "subset": label,
            "model": model,
            "sites": len(sample),
            "mae": mae,
            "mae_ci_low": ci_low,
            "mae_ci_high": ci_high,
            "bias": bias,
            "rmse": rmse,
            "weighted_mae": np.average(np.abs(errors), weights=weights)
        })

    return records


def calculate_correlations(df, feature_columns, label):
    """Calculate Spearman correlations for every environmental feature."""
    records = []

    for feature in feature_columns:
        # use identical sites for all three sources
        required = [feature] + [f"{source}_prevalence" for source in SOURCES]
        sample = df.dropna(subset=required)

        if len(sample) < 5 or sample[feature].nunique() < 2:
            continue

        record = {"subset": label, "feature": feature, "sites": len(sample)}

        for source in SOURCES:
            target = sample[f"{source}_prevalence"]

            if target.nunique() < 2:
                rho, pvalue = np.nan, np.nan
            else:
                rho, pvalue = spearmanr(sample[feature], target)

            record[f"{source}_rho"] = rho
            record[f"{source}_pvalue"] = pvalue

        records.append(record)

    if not records:
        return pd.DataFrame()

    result = pd.DataFrame(records)

    # correct for multiple comparisons separately for each label source
    for source in SOURCES:
        column = f"{source}_pvalue"
        valid = result[column].notna()
        result[f"{source}_qvalue"] = np.nan

        if valid.any():
            result.loc[valid, f"{source}_qvalue"] = multipletests(
                result.loc[valid, column], method="fdr_bh"
            )[1]

    result["human_abs_rho"] = result["human_rho"].abs()
    return result.sort_values("human_abs_rho", ascending=False)


def plot_prevalence_comparison(df):
    """Plot model-estimated versus human-annotated bleaching prevalence."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    for ax, model in zip(axes, MODELS):
        sample = df.dropna(subset=["human_prevalence", f"{model}_prevalence"])
        sizes = 20 + sample["human_coral_points"] * 2

        ax.scatter(
            sample["human_prevalence"], sample[f"{model}_prevalence"],
            s=sizes, alpha=0.65, edgecolors="black", linewidths=0.4
        )

        ax.plot([0, 1], [0, 1], "--", linewidth=1)
        ax.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.03),
               xlabel="Human bleaching prevalence",
               ylabel="Predicted bleaching prevalence",
               title=model.capitalize())
        ax.grid(alpha=0.2)

    fig.suptitle("Site-level bleaching prevalence estimation (2019)")
    fig.tight_layout()
    fig.savefig(FIGURE_ROOT / "prevalence_comparison.png", dpi=200)
    plt.close(fig)


def plot_environmental_scatter(df, feature, filename):
    """Compare environmental associations across human and automated labels."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)

    for ax, source in zip(axes, SOURCES):
        sample = df.dropna(subset=[feature, f"{source}_prevalence"])
        sizes = 20 + sample["human_coral_points"] * 2

        ax.scatter(
            sample[feature], sample[f"{source}_prevalence"],
            s=sizes, alpha=0.65, edgecolors="black", linewidths=0.4
        )

        rho = (
            spearmanr(sample[feature], sample[f"{source}_prevalence"]).statistic
            if len(sample) >= 5
            and sample[feature].nunique() > 1
            and sample[f"{source}_prevalence"].nunique() > 1
            else np.nan
        )

        ax.set(
            title=f"{source.capitalize()} (rho={rho:.3f})",
            xlabel=feature.replace("_", " "),
            ylim=(-0.05, 1.05)
        )
        ax.grid(alpha=0.2)

    axes[0].set_ylabel("Bleaching prevalence")
    fig.suptitle("Environmental stress and coral bleaching (2019)")
    fig.tight_layout()
    fig.savefig(FIGURE_ROOT / filename, dpi=200)
    plt.close(fig)


def plot_correlation_heatmap(correlations):
    """Visualize correlations for the strongest human-associated features."""
    top = correlations.head(20).copy()

    if top.empty:
        return

    matrix = top[[f"{source}_rho" for source in SOURCES]].to_numpy()

    fig, ax = plt.subplots(figsize=(8, 9))
    im = ax.imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm", aspect="auto")

    ax.set_xticks(range(len(SOURCES)), [source.capitalize() for source in SOURCES])
    ax.set_yticks(range(len(top)), top["feature"])

    for i in range(len(top)):
        for j in range(len(SOURCES)):
            if np.isfinite(matrix[i, j]):
                ax.text(j, i, f"{matrix[i, j]:+.2f}", ha="center", va="center", fontsize=8)

    fig.colorbar(im, ax=ax, label="Spearman correlation")
    ax.set_title("Top 20 thermal-feature associations with human bleaching")
    fig.tight_layout()
    fig.savefig(FIGURE_ROOT / "thermal_correlation_heatmap.png", dpi=200)
    plt.close(fig)


def main():
    df, feature_columns = load_data()

    subsets = {
        "all_2019": df,
        "min10_2019": df[df["human_coral_points"] >= 10],
        "min30_2019": df[df["human_coral_points"] >= 30],
        "no_substitutions_2019": df[~df["substituted"]]
    }

    evaluations = []
    correlations = []

    for label, sample in subsets.items():
        evaluations.extend(evaluate_prevalence(sample, label))
        result = calculate_correlations(sample, feature_columns, label)

        if not result.empty:
            correlations.append(result)

        print(f"\n{'=' * 60}")
        print(f"{label.upper()} — {len(sample)} sites")
        print(f"{'=' * 60}")

        for record in evaluations:
            if record["subset"] != label:
                continue

            print(
                f"{record['model'].capitalize()}: "
                f"MAE={record['mae']:.4f}, "
                f"95% CI=({record['mae_ci_low']:.4f}, {record['mae_ci_high']:.4f}), "
                f"weighted MAE={record['weighted_mae']:.4f}, "
                f"bias={record['bias']:+.4f}, "
                f"RMSE={record['rmse']:.4f}"
            )

        if not result.empty:
            print("\nTop 10 environmental correlations:")
            print(result[[
                "feature", "human_rho", "reefvision_rho",
                "coralnet_rho", "human_qvalue"
            ]].head(10).to_string(index=False, float_format=lambda x: f"{x:+.3f}"))

            print(f"\nFeatures evaluated: {len(result)}")
            print(f"Human associations with FDR q<0.05: {(result['human_qvalue'] < 0.05).sum()}")

    evaluation_df = pd.DataFrame(evaluations)
    correlation_df = pd.concat(correlations, ignore_index=True)

    evaluation_df.to_csv(DATA_ROOT / "prevalence_evaluation.csv", index=False)
    correlation_df.to_csv(DATA_ROOT / "feature_correlations.csv", index=False)

    # generate visualizations from the primary 2019 dataset
    primary = subsets["all_2019"]
    primary_correlations = correlation_df[correlation_df["subset"] == "all_2019"]

    plot_prevalence_comparison(primary)
    plot_environmental_scatter(primary, "dhw_survey", "dhw_vs_bleaching.png")
    plot_environmental_scatter(primary, "dhw_max_90d", "peak_dhw_vs_bleaching.png")
    plot_correlation_heatmap(primary_correlations)

    print("\nOUTPUTS")
    print(f"Environmental features: {len(feature_columns)}")
    print(f"Site observations: {len(primary)}")
    print(f"Saved statistical results to: {DATA_ROOT}")
    print(f"Saved figures to: {FIGURE_ROOT}")


if __name__ == "__main__":
    main()
