
"""Analyze coral bleaching prevalence against thermal and nonthermal ocean conditions."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "outputs/environmental"
FIGURE_ROOT = DATA_ROOT / "figures"

SOURCES = ["human", "reefvision", "coralnet"]
MODELS = ["reefvision", "coralnet"]
N_BOOTSTRAP = 2000
MIN_CORRELATION_SITES = 5

METADATA = {
    "site", "date", "latitude", "longitude",
    "grid_latitude", "grid_longitude",
    "grid_distance_km", "substituted"
}

PLOT_FEATURES = [
    "dhw_survey",
    "dhw_max_90d",
    "hotspot_episodes_ge1_90d",
    "par_mean_90d",
    "chlorophyll_mean_90d",
    "wave_height_mean_90d",
    "wind_speed_mean_90d"
]


def feature_category(feature):
    """Identify the environmental source of a feature."""
    if feature.startswith("par_"):
        return "light"
    if feature.startswith("chlorophyll_"):
        return "water_quality"
    if feature.startswith("wave_"):
        return "waves"
    if feature.startswith("wind_"):
        return "wind"
    return "thermal"


def is_environmental_feature(column):
    """Exclude metadata and data-completeness indicators from correlations."""
    if column in METADATA:
        return False
    if column.endswith(("_valid_90d", "_valid_30d", "_valid_days_90d", "_valid_days_30d")):
        return False
    if "valid_days" in column or "complete_days" in column:
        return False
    if column.startswith(("par_valid_", "chlorophyll_valid_", "wave_valid_", "wind_valid_")):
        return False
    if column.endswith(("_records", "_coverage", "_distance_km")):
        return False
    return True


def load_data():
    """Merge bleaching predictions with all available environmental features."""
    predictions = pd.read_csv(DATA_ROOT / "site_bleaching_predictions.csv")
    thermal = pd.read_csv(DATA_ROOT / "site_thermal_features.csv")
    nonthermal = pd.read_csv(DATA_ROOT / "site_nonthermal_features.csv")

    for frame in [predictions, thermal, nonthermal]:
        frame["date"] = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")

    # thermal coverage is complete; nonthermal coverage can be incomplete
    df = predictions.merge(thermal, on=["site", "date"], how="left", validate="one_to_one")

    if df["dhw_survey"].isna().any():
        raise ValueError("Some prediction sites are missing thermal measurements")

    overlapping = (set(nonthermal.columns) & set(df.columns)) - {"site", "date"}
    if overlapping:
        raise ValueError(f"Unexpected overlapping feature columns: {sorted(overlapping)}")

    df = df.merge(nonthermal, on=["site", "date"], how="left", validate="one_to_one")

    df["date"] = pd.to_datetime(df["date"])
    df["substituted"] = df["substituted"].astype(str).str.lower().eq("true")

    # use 2019 survey sites containing human-annotated coral
    df = df[(df["date"].dt.year == 2019) & (df["human_coral_points"] > 0)].copy()

    # days since a peak of zero DHW is not biologically meaningful
    if "dhw_days_since_peak" in df:
        df.loc[df["dhw_max_90d"] <= 0, "dhw_days_since_peak"] = np.nan

    candidates = list(thermal.columns) + [
        col for col in nonthermal.columns if col not in {"site", "date"}
    ]

    feature_columns = list(dict.fromkeys(
        col for col in candidates
        if col in df.columns
        and is_environmental_feature(col)
        and pd.api.types.is_numeric_dtype(df[col])
    ))

    df.to_csv(DATA_ROOT / "spatial_analysis_2019.csv", index=False)

    return df, feature_columns


def bootstrap_ci(values):
    """Calculate a site-resampled 95% confidence interval for the mean."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) < 2:
        return np.nan, np.nan

    rng = np.random.default_rng(42)
    samples = rng.choice(values, size=(N_BOOTSTRAP, len(values)), replace=True)
    estimates = samples.mean(axis=1)
    return tuple(np.percentile(estimates, [2.5, 97.5]))


def evaluate_prevalence(df, label):
    """Evaluate site-level bleaching prevalence against human annotations."""
    records = []

    for model in MODELS:
        sample = df.dropna(subset=["human_prevalence", f"{model}_prevalence"])

        if sample.empty:
            continue

        error = (sample[f"{model}_prevalence"] - sample["human_prevalence"]).to_numpy()
        weights = sample["human_coral_points"].to_numpy(dtype=float)
        ci_low, ci_high = bootstrap_ci(np.abs(error))

        records.append({
            "subset": label,
            "model": model,
            "sites": len(sample),
            "mae": np.abs(error).mean(),
            "mae_ci_low": ci_low,
            "mae_ci_high": ci_high,
            "weighted_mae": np.average(np.abs(error), weights=weights),
            "bias": error.mean(),
            "rmse": np.sqrt(np.mean(error ** 2))
        })

    return records


def calculate_correlations(df, features, label):
    """Evaluate every environmental feature on identical sites for all label sources."""
    records = []
    targets = [f"{source}_prevalence" for source in SOURCES]

    for feature in features:
        sample = df.dropna(subset=[feature] + targets)

        if len(sample) < MIN_CORRELATION_SITES or sample[feature].nunique() < 2:
            continue

        record = {
            "subset": label,
            "category": feature_category(feature),
            "feature": feature,
            "sites": len(sample)
        }

        for source in SOURCES:
            y = sample[f"{source}_prevalence"]

            if y.nunique() < 2:
                rho, pvalue = np.nan, np.nan
            else:
                result = spearmanr(sample[feature], y)
                rho, pvalue = float(result.statistic), float(result.pvalue)

            record[f"{source}_rho"] = rho
            record[f"{source}_pvalue"] = pvalue

        records.append(record)

    if not records:
        return pd.DataFrame()

    result = pd.DataFrame(records)

    # correct across all tested features within each analysis subset
    for source in SOURCES:
        p_column = f"{source}_pvalue"
        q_column = f"{source}_qvalue"
        valid = result[p_column].notna()

        result[q_column] = np.nan
        if valid.any():
            result.loc[valid, q_column] = multipletests(
                result.loc[valid, p_column], method="fdr_bh"
            )[1]

    result["human_abs_rho"] = result["human_rho"].abs()
    return result.sort_values("human_abs_rho", ascending=False)


def print_feature_coverage(df, features):
    """Summarize usable observations for each environmental category."""
    print("\nENVIRONMENTAL FEATURE COVERAGE")

    for category in ["thermal", "light", "water_quality", "waves", "wind"]:
        columns = [feature for feature in features if feature_category(feature) == category]

        if not columns:
            continue

        counts = df[columns].notna().sum()
        print(
            f"{category:14s}: {len(columns):3d} features | "
            f"site coverage {counts.min()}–{counts.max()}/{len(df)}"
        )


def print_correlations(result):
    """Display strongest observed associations by environmental category."""
    if result.empty:
        print("No usable environmental correlations.")
        return

    print(f"\nFeatures evaluated: {len(result)}")
    print(f"Human FDR q<0.05: {(result['human_qvalue'] < 0.05).sum()}")

    print("\nTOP 10 OVERALL")
    columns = ["feature", "sites", "human_rho", "reefvision_rho", "coralnet_rho", "human_qvalue"]
    print(result[columns].head(10).to_string(index=False, float_format=lambda x: f"{x:+.3f}"))

    for category in ["thermal", "light", "water_quality", "waves", "wind"]:
        subset = result[result["category"] == category]

        if subset.empty:
            continue

        print(f"\n{category.upper()} — strongest associations")
        print(subset[columns].head(5).to_string(index=False, float_format=lambda x: f"{x:+.3f}"))


def compare_common_sites(df, features):
    """Compare environmental categories using shared reef-site subsets."""
    print("\nCOMMON-SITE COMPARISONS")

    references = [
        "dhw_survey",
        "hotspot_episodes_ge1_90d",
        "par_mean_90d",
        "chlorophyll_mean_90d",
        "wave_height_mean_90d",
        "wind_speed_mean_90d"
    ]
    references = [feature for feature in references if feature in features]

    for feature in references:
        if feature_category(feature) == "thermal":
            continue

        sample = df.dropna(subset=[
            feature, "dhw_survey", "human_prevalence",
            "reefvision_prevalence", "coralnet_prevalence"
        ])

        if len(sample) < MIN_CORRELATION_SITES:
            print(f"{feature}: insufficient common sites ({len(sample)})")
            continue

        print(f"\n{feature}: {len(sample)} sites")

        for source in SOURCES:
            y = sample[f"{source}_prevalence"]

            if y.nunique() < 2:
                continue

            if sample[feature].nunique() < 2 or sample["dhw_survey"].nunique() < 2:
                continue

            rho_feature = spearmanr(sample[feature], y).statistic
            rho_dhw = spearmanr(sample["dhw_survey"], y).statistic

            print(
                f"  {source:10s}: {feature} rho={rho_feature:+.3f} | "
                f"DHW rho={rho_dhw:+.3f}"
            )


def plot_prevalence_comparison(df):
    """Plot ReefVision and CoralNet prevalence estimates against human annotations."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    for ax, model in zip(axes, MODELS):
        sample = df.dropna(subset=["human_prevalence", f"{model}_prevalence"])

        ax.scatter(
            sample["human_prevalence"], sample[f"{model}_prevalence"],
            s=20 + 2 * sample["human_coral_points"],
            alpha=0.65, edgecolors="black", linewidths=0.4
        )

        ax.plot([0, 1], [0, 1], "--", linewidth=1)
        ax.set(
            xlim=(-0.03, 1.03), ylim=(-0.03, 1.03),
            xlabel="Human bleaching prevalence",
            ylabel="Predicted bleaching prevalence",
            title=model.capitalize()
        )
        ax.grid(alpha=0.2)

    fig.suptitle("Site-level bleaching prevalence estimation (2019)")
    fig.tight_layout()
    fig.savefig(FIGURE_ROOT / "prevalence_comparison.png", dpi=200)
    plt.close(fig)


def plot_environmental_scatter(df, feature):
    """Compare one environmental feature with all three bleaching estimates."""
    targets = [f"{source}_prevalence" for source in SOURCES]
    sample = df.dropna(subset=[feature] + targets)

    if len(sample) < MIN_CORRELATION_SITES or sample[feature].nunique() < 2:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True, sharey=True)

    for ax, source in zip(axes, SOURCES):
        y = sample[f"{source}_prevalence"]

        ax.scatter(
            sample[feature], y,
            s=20 + 2 * sample["human_coral_points"],
            alpha=0.65, edgecolors="black", linewidths=0.4
        )

        rho = spearmanr(sample[feature], y).statistic if y.nunique() > 1 else np.nan

        ax.set(
            title=f"{source.capitalize()} (rho={rho:+.3f})",
            xlabel=feature.replace("_", " "),
            ylim=(-0.05, 1.05)
        )
        ax.grid(alpha=0.2)

    axes[0].set_ylabel("Bleaching prevalence")
    fig.suptitle(f"{feature} vs. bleaching prevalence (n={len(sample)})")
    fig.tight_layout()
    fig.savefig(FIGURE_ROOT / f"{feature}_vs_bleaching.png", dpi=200)
    plt.close(fig)


def plot_correlation_heatmap(correlations, filename, title, count=20):
    """Plot the strongest feature associations with human bleaching."""
    if correlations.empty:
        return

    top = correlations.head(count)
    matrix = top[[f"{source}_rho" for source in SOURCES]].to_numpy()

    fig, ax = plt.subplots(figsize=(8, max(5, len(top) * 0.42 + 2)))
    im = ax.imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm", aspect="auto")

    ax.set_xticks(range(len(SOURCES)), [source.capitalize() for source in SOURCES])
    ax.set_yticks(range(len(top)), [f"{row.feature} (n={row.sites})" for row in top.itertuples()])

    for i in range(len(top)):
        for j in range(len(SOURCES)):
            if np.isfinite(matrix[i, j]):
                ax.text(j, i, f"{matrix[i, j]:+.2f}", ha="center", va="center", fontsize=8)

    fig.colorbar(im, ax=ax, label="Spearman correlation")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(FIGURE_ROOT / filename, dpi=200)
    plt.close(fig)


def main():
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    df, features = load_data()

    print(f"\nPrimary 2019 sites: {len(df)}")
    print_feature_coverage(df, features)

    subsets = {
        "all_2019": df,
        "min10_2019": df[df["human_coral_points"] >= 10],
        "min30_2019": df[df["human_coral_points"] >= 30],
        "no_substitutions_2019": df[~df["substituted"]]
    }

    evaluations = []
    correlations = []

    for label, sample in subsets.items():
        evaluation = evaluate_prevalence(sample, label)
        result = calculate_correlations(sample, features, label)

        evaluations.extend(evaluation)
        if not result.empty:
            correlations.append(result)

        print(f"\n{'=' * 65}")
        print(f"{label.upper()} — {len(sample)} sites")
        print(f"{'=' * 65}")

        for record in evaluation:
            print(
                f"{record['model'].capitalize()}: "
                f"MAE={record['mae']:.4f}, "
                f"95% CI=({record['mae_ci_low']:.4f}, {record['mae_ci_high']:.4f}), "
                f"weighted MAE={record['weighted_mae']:.4f}, "
                f"bias={record['bias']:+.4f}, "
                f"RMSE={record['rmse']:.4f}"
            )

        print_correlations(result)

    evaluation_df = pd.DataFrame(evaluations)
    correlation_df = pd.concat(correlations, ignore_index=True)

    evaluation_df.to_csv(DATA_ROOT / "prevalence_evaluation.csv", index=False)
    correlation_df.to_csv(DATA_ROOT / "feature_correlations.csv", index=False)

    # compare nonthermal and DHW associations on identical site subsets
    compare_common_sites(subsets["all_2019"], features)
    compare_common_sites(subsets["min10_2019"], features)

    # create figures using the primary sample
    primary = subsets["all_2019"]
    primary_correlations = correlation_df[correlation_df["subset"] == "all_2019"]

    plot_prevalence_comparison(primary)

    for feature in PLOT_FEATURES:
        if feature in features:
            plot_environmental_scatter(primary, feature)

    plot_correlation_heatmap(
        primary_correlations,
        "environmental_correlation_heatmap.png",
        "Top 20 environmental associations with human bleaching"
    )

    nonthermal = primary_correlations[primary_correlations["category"] != "thermal"]
    plot_correlation_heatmap(
        nonthermal,
        "nonthermal_correlation_heatmap.png",
        "Nonthermal associations with human bleaching",
        count=20
    )

    print("\nOUTPUTS")
    print(f"Environmental features available: {len(features)}")
    print(f"Site observations: {len(primary)}")
    print(f"Statistical results: {DATA_ROOT}")
    print(f"Figures: {FIGURE_ROOT}")


if __name__ == "__main__":
    main()
