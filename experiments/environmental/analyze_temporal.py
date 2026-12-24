
"""Explore global coral bleaching trends, repeated surveys and environmental relationships."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "outputs/environmental/global_bleaching"
FIGURE_ROOT = DATA_ROOT / "figures"

MIN_CORRELATION_SITES = 20
MIN_ANNUAL_SITES = 10
MAJOR_SOURCES = ["Reef_Check", "Donner", "AGRRA", "FRRP"]

# Original environmental measurements included in the global database
ENVIRONMENTAL = [
    "ClimSST", "Temperature_Mean", "Temperature_Minimum",
    "Temperature_Maximum", "Temperature_Kelvin_Standard_Deviation",
    "Windspeed", "Turbidity", "Cyclone_Frequency", "Distance_to_Shore",
    "SSTA", "SSTA_Mean", "SSTA_Minimum", "SSTA_Maximum",
    "SSTA_Standard_Deviation", "SSTA_Frequency", "SSTA_DHW",
    "SSTA_DHWMax", "SSTA_DHWMean",
    "TSA", "TSA_Mean", "TSA_Minimum", "TSA_Maximum",
    "TSA_Standard_Deviation", "TSA_Frequency", "TSA_DHW",
    "TSA_DHWMax", "TSA_DHWMean"
]


def load_data():
    """Load cleaned sampling events and normalize relevant numeric fields."""
    df = pd.read_csv(DATA_ROOT / "sampling_events.csv", na_values=["nd", "ND", ""], low_memory=False)

    numeric = ["Date_Year", "Percent_Bleaching", "Latitude_Degrees", "Longitude_Degrees"] + ENVIRONMENTAL

    for column in numeric:
        if column in df:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df[
        df["Date_Year"].between(1980, 2020)
        & df["Percent_Bleaching"].between(0, 100)
        & df["Site_ID"].notna()
        & df["Data_Source"].notna()
    ].copy()

    df["year"] = df["Date_Year"].astype(int)
    df["site_key"] = df["Data_Source"].astype(str) + ":" + df["Site_ID"].astype(str)

    if df["Sample_ID"].duplicated().any():
        raise ValueError("Sampling events contain duplicate Sample_ID values")

    return df


def available_environmental_columns(df):
    """Identify numeric environmental measurements with usable variation."""
    return [
        column for column in ENVIRONMENTAL
        if column in df and df[column].notna().sum() >= MIN_CORRELATION_SITES
        and df[column].nunique() >= 2
    ]


def aggregate_site_year(df, environmental):
    """Represent each surveyed reef once per year."""
    aggregations = {
        "bleaching": ("Percent_Bleaching", "mean"),
        "events": ("Sample_ID", "size"),
        "ocean": ("Ocean_Name", "first"),
        "realm": ("Realm_Name", "first"),
        "ecoregion": ("Ecoregion_Name", "first"),
        "country": ("Country_Name", "first"),
        "latitude": ("Latitude_Degrees", "median"),
        "longitude": ("Longitude_Degrees", "median")
    }

    for column in environmental:
        aggregations[column] = (column, "mean")

    return df.groupby(["Data_Source", "site_key", "year"], as_index=False).agg(**aggregations)


def annual_summary(site_year, group_column):
    """Summarize bleaching across sites surveyed each year."""
    return site_year.groupby([group_column, "year"], dropna=False).agg(
        sites=("site_key", "nunique"),
        mean_bleaching=("bleaching", "mean"),
        median_bleaching=("bleaching", "median"),
        bleaching_frequency=("bleaching", lambda x: (x > 0).mean()),
        total_events=("events", "sum")
    ).reset_index()


def repeated_site_analysis(site_year, environmental):
    """Calculate first-to-last changes and consecutive survey transitions."""
    df = site_year.sort_values(["site_key", "year"]).copy()
    site_counts = df.groupby("site_key")["year"].nunique()
    df = df[df["site_key"].isin(site_counts[site_counts >= 2].index)].copy()

    grouped = df.groupby("site_key")

    first = grouped.first().add_prefix("first_")
    last = grouped.last().add_prefix("last_")

    changes = first.join(last).reset_index()
    changes["years_elapsed"] = changes["last_year"] - changes["first_year"]
    changes["bleaching_change"] = changes["last_bleaching"] - changes["first_bleaching"]
    changes["annualized_change"] = changes["bleaching_change"] / changes["years_elapsed"]

    for column in environmental:
        changes[f"change_{column}"] = changes[f"last_{column}"] - changes[f"first_{column}"]

    # successive observations retain each site's actual survey gaps
    for column in ["year", "bleaching"] + environmental:
        df[f"previous_{column}"] = df.groupby("site_key")[column].shift()

    transitions = df.dropna(subset=["previous_year"]).copy()
    transitions["years_elapsed"] = transitions["year"] - transitions["previous_year"]
    transitions["bleaching_change"] = transitions["bleaching"] - transitions["previous_bleaching"]

    for column in environmental:
        transitions[f"change_{column}"] = transitions[column] - transitions[f"previous_{column}"]

    return df, changes, transitions


def correlation_table(df, target, features, group_name, scope):
    """Calculate exploratory Spearman associations with FDR correction."""
    records = []

    for column in features:
        if column not in df:
            continue

        sample = df[[target, column]].replace([np.inf, -np.inf], np.nan).dropna()

        if len(sample) < MIN_CORRELATION_SITES:
            continue
        if sample[target].nunique() < 2 or sample[column].nunique() < 2:
            continue

        result = spearmanr(sample[column], sample[target])

        records.append({
            "scope": scope,
            "group": group_name,
            "feature": column,
            "sites_or_pairs": len(sample),
            "rho": float(result.statistic),
            "pvalue": float(result.pvalue)
        })

    if not records:
        return pd.DataFrame()

    output = pd.DataFrame(records)
    output["qvalue"] = multipletests(output["pvalue"], method="fdr_bh")[1]
    return output.sort_values("rho", key=lambda x: x.abs(), ascending=False)


def analyze_environment(site_year, transitions, environmental):
    """Explore cross-sectional and within-site environmental relationships."""
    tables = []

    # between-site associations
    groups = [("all", site_year)]
    groups += [(source, group) for source, group in site_year.groupby("Data_Source")]

    for name, group in groups:
        result = correlation_table(group, "bleaching", environmental, name, "site_year")
        if not result.empty:
            tables.append(result)

    # within-site changes between successive survey years
    change_features = [f"change_{column}" for column in environmental]

    groups = [("all", transitions)]
    groups += [(source, group) for source, group in transitions.groupby("Data_Source")]

    for name, group in groups:
        result = correlation_table(group, "bleaching_change", change_features, name, "within_site_change")
        if not result.empty:
            tables.append(result)

    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def geographic_audit(df):
    """Identify site identifiers with substantial coordinate inconsistencies."""
    coordinates = df.groupby("site_key").agg(
        records=("Sample_ID", "size"),
        latitude_range=("Latitude_Degrees", lambda x: x.max() - x.min()),
        longitude_range=("Longitude_Degrees", lambda x: x.max() - x.min())
    ).reset_index()

    # screening threshold only; coordinate differences are in degrees
    coordinates["flag_coordinate_variation"] = (
        (coordinates["latitude_range"] > 0.01)
        | (coordinates["longitude_range"] > 0.01)
    )

    return coordinates


def plot_annual(summary, group_column, filename):
    """Plot observed annual bleaching and survey coverage."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    if group_column == "Data_Source":
        groups = MAJOR_SOURCES
    else:
        groups = summary.groupby(group_column)["sites"].sum().nlargest(6).index

    for name in groups:
        group = summary[
            (summary[group_column] == name)
            & (summary["sites"] >= MIN_ANNUAL_SITES)
        ].sort_values("year")

        if group.empty:
            continue

        axes[0].plot(group["year"], group["mean_bleaching"], marker=".", label=str(name))
        axes[1].plot(group["year"], group["sites"], marker=".", label=str(name))

    axes[0].set_ylabel("Mean bleaching (%)")
    axes[1].set_ylabel("Sites surveyed")
    axes[1].set_xlabel("Year")
    axes[0].set_title(f"Annual coral bleaching by {group_column}")
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)

    for ax in axes:
        ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(FIGURE_ROOT / filename, dpi=200)
    plt.close(fig)


def plot_relative_years(repeated):
    """Visualize within-site changes relative to first observation."""
    df = repeated.sort_values(["site_key", "year"]).copy()
    grouped = df.groupby("site_key")

    df["first_year"] = grouped["year"].transform("first")
    df["first_bleaching"] = grouped["bleaching"].transform("first")
    df["years_since_first"] = df["year"] - df["first_year"]
    df["change_from_first"] = df["bleaching"] - df["first_bleaching"]

    summary = df.groupby(["Data_Source", "years_since_first"], as_index=False).agg(
        mean_change=("change_from_first", "mean"),
        sites=("site_key", "nunique")
    )

    fig, ax = plt.subplots(figsize=(11, 5))

    for source in MAJOR_SOURCES:
        group = summary[
            (summary["Data_Source"] == source)
            & (summary["sites"] >= 5)
        ].sort_values("years_since_first")

        if not group.empty:
            ax.plot(group["years_since_first"], group["mean_change"], marker=".", label=source)

    ax.axhline(0, linestyle="--", linewidth=1)
    ax.set(
        xlabel="Years since first recorded survey",
        ylabel="Mean change in bleaching (percentage points)",
        title="Within-site bleaching changes"
    )
    ax.grid(alpha=0.2)
    ax.legend()

    fig.tight_layout()
    fig.savefig(FIGURE_ROOT / "within_site_changes.png", dpi=200)
    plt.close(fig)

    return summary


def plot_environmental_relationships(site_year, transitions, environmental):
    """Plot selected environmental relationships at and between sites."""
    candidates = ["SSTA_DHW", "SSTA", "TSA_DHW", "Temperature_Mean", "Windspeed"]
    candidates = [col for col in candidates if col in environmental]

    if not candidates:
        return

    fig, axes = plt.subplots(len(candidates), 2, figsize=(12, 4 * len(candidates)), squeeze=False)

    for ax_row, variable in zip(axes, candidates):
        sample = site_year[[variable, "bleaching"]].dropna()
        ax_row[0].scatter(sample[variable], sample["bleaching"], alpha=0.15, s=12)
        ax_row[0].set(xlabel=variable, ylabel="Bleaching (%)", title=f"Across site-years: {variable}")

        delta = f"change_{variable}"
        sample = transitions[[delta, "bleaching_change"]].dropna()
        ax_row[1].scatter(sample[delta], sample["bleaching_change"], alpha=0.15, s=12)
        ax_row[1].axhline(0, color="grey", linewidth=1)
        ax_row[1].set(xlabel=f"Change in {variable}", ylabel="Change in bleaching (pp)",
                      title=f"Within-site changes: {variable}")

        for ax in ax_row:
            ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(FIGURE_ROOT / "environmental_relationships.png", dpi=200)
    plt.close(fig)


def main():
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)

    df = load_data()
    environmental = available_environmental_columns(df)

    site_year = aggregate_site_year(df, environmental)
    annual_source = annual_summary(site_year, "Data_Source")
    annual_ocean = annual_summary(site_year, "ocean")
    annual_realm = annual_summary(site_year, "realm")

    repeated, changes, transitions = repeated_site_analysis(site_year, environmental)
    correlations = analyze_environment(site_year, transitions, environmental)
    coordinates = geographic_audit(df)
    relative = plot_relative_years(repeated)

    outputs = {
        "site_year_bleaching.csv": site_year,
        "annual_by_source.csv": annual_source,
        "annual_by_ocean.csv": annual_ocean,
        "annual_by_realm.csv": annual_realm,
        "repeated_site_years.csv": repeated,
        "within_site_changes.csv": changes,
        "survey_transitions.csv": transitions,
        "environmental_correlations.csv": correlations,
        "site_coordinate_audit.csv": coordinates,
        "relative_year_summary.csv": relative
    }

    for filename, frame in outputs.items():
        frame.to_csv(DATA_ROOT / filename, index=False)

    plot_annual(annual_source, "Data_Source", "annual_by_source.png")
    plot_annual(annual_ocean, "ocean", "annual_by_ocean.png")
    plot_annual(annual_realm, "realm", "annual_by_realm.png")
    plot_environmental_relationships(site_year, transitions, environmental)

    print("\nGLOBAL TEMPORAL ANALYSIS")
    print(f"Sampling events: {len(df):,}")
    print(f"Unique sites: {site_year['site_key'].nunique():,}")
    print(f"Site-year observations: {len(site_year):,}")
    print(f"Repeated sites: {repeated['site_key'].nunique():,}")
    print(f"Consecutive survey pairs: {len(transitions):,}")
    print(f"Environmental predictors: {len(environmental)}")
    print(f"Sites with coordinate variation flags: {coordinates['flag_coordinate_variation'].sum():,}")

    print("\nREPEATED SITES BY PROGRAM")
    print(repeated.groupby("Data_Source")["site_key"].nunique().sort_values(ascending=False).to_string())

    print("\nFIRST-TO-LAST BLEACHING CHANGE")
    print(changes["bleaching_change"].describe().to_string())

    print("\nSURVEY GAPS IN YEARS")
    print(transitions["years_elapsed"].describe().to_string())

    if not correlations.empty:
        for scope in ["site_year", "within_site_change"]:
            group = correlations[
                (correlations["scope"] == scope)
                & (correlations["group"] == "all")
            ].sort_values("rho", key=lambda x: x.abs(), ascending=False)

            print(f"\nTOP 10 {scope.upper()} ENVIRONMENTAL CORRELATIONS")
            print(group[["feature", "sites_or_pairs", "rho", "pvalue", "qvalue"]].head(10).to_string(index=False))
            print(f"FDR q<0.05: {(group['qvalue'] < 0.05).sum()}")

    print(f"\nSaved tables: {DATA_ROOT}")
    print(f"Saved figures: {FIGURE_ROOT}")


if __name__ == "__main__":
    main()
