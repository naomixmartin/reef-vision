
"""Inspect the Global Coral Bleaching Database for longitudinal analysis."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data/raw/global_bleaching/global_bleaching_environmental.csv"
OUTPUT_ROOT = ROOT / "outputs/environmental/global_bleaching"


def main():
    df = pd.read_csv(DATA_PATH, na_values=["nd", "ND", ""], low_memory=False)

    numeric_columns = [
        "Site_ID", "Sample_ID", "Date_Year", "Date_Month", "Date_Day",
        "Percent_Bleaching", "Latitude_Degrees", "Longitude_Degrees"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    valid = df[df["Percent_Bleaching"].between(0, 100)].copy()

    print("\nDATASET SUMMARY")
    print(f"Records: {len(df):,}")
    print(f"Unique sites: {df['Site_ID'].nunique():,}")
    print(f"Unique samples: {df['Sample_ID'].nunique():,}")
    print(f"Duplicate sample IDs: {df['Sample_ID'].duplicated().sum():,}")
    print(f"Years: {df['Date_Year'].min():.0f}–{df['Date_Year'].max():.0f}")

    print("\nBLEACHING DATA")
    print(f"Numeric bleaching percentages: {df['Percent_Bleaching'].notna().sum():,}")
    print(f"Valid bleaching percentages (0–100): {len(valid):,}")
    print("\nBleaching level categories:")
    print(df["Bleaching_Level"].value_counts(dropna=False).head(15).to_string())

    print("\nREPEATED SITE OBSERVATIONS")
    site_years = df.dropna(subset=["Site_ID", "Date_Year"]).groupby("Site_ID")["Date_Year"].nunique()

    for years in [2, 3, 5, 10]:
        print(f"Sites observed in >= {years} years: {(site_years >= years).sum():,}")

    valid_years = valid.dropna(subset=["Site_ID", "Date_Year"]).groupby("Site_ID")["Date_Year"].nunique()

    print(f"\nSites with numeric bleaching in >=2 years: {(valid_years >= 2).sum():,}")
    print(f"Sites with numeric bleaching in >=3 years: {(valid_years >= 3).sum():,}")

    print("\nOBSERVATIONS BY YEAR")
    yearly = df.groupby("Date_Year").agg(
        records=("Sample_ID", "size"),
        sites=("Site_ID", "nunique"),
        numeric_bleaching=("Percent_Bleaching", lambda x: x.between(0, 100).sum())
    )
    print(yearly.to_string())

    print("\nDATA SOURCES")
    print(df["Data_Source"].value_counts(dropna=False).head(20).to_string())

    print("\nBLEACHING AVAILABILITY BY SOURCE")
    source_summary = df.groupby("Data_Source").agg(
        records=("Sample_ID", "size"),
        numeric_bleaching=("Percent_Bleaching", lambda x: x.between(0, 100).sum()),
        sites=("Site_ID", "nunique")
    ).sort_values("records", ascending=False)
    print(source_summary.head(20).to_string())

    # save reproducible audit summaries without modifying original data
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    yearly.to_csv(OUTPUT_ROOT / "yearly_coverage.csv")
    source_summary.to_csv(OUTPUT_ROOT / "source_coverage.csv")

    repeated_sites = valid_years[valid_years >= 2].rename("years_with_bleaching")
    repeated_sites.to_csv(OUTPUT_ROOT / "repeated_sites.csv")

    # investigate repeated sampling identifiers and measurement consistency
    duplicates = df[df.duplicated("Sample_ID", keep=False)].copy()

    sample_summary = duplicates.groupby("Sample_ID").agg(
        rows=("Sample_ID", "size"),
        sites=("Site_ID", "nunique"),
        dates=("Date", "nunique"),
        sources=("Data_Source", "nunique"),
        bleaching_values=("Percent_Bleaching", "nunique"),
        depths=("Depth_m", "nunique")
    )

    print("\nDUPLICATE SAMPLE AUDIT")
    print(f"Repeated sample IDs: {len(sample_summary):,}")
    print(f"Repeated IDs spanning multiple sites: {(sample_summary['sites'] > 1).sum():,}")
    print(f"Repeated IDs spanning multiple dates: {(sample_summary['dates'] > 1).sum():,}")
    print(f"Repeated IDs with different bleaching values: {(sample_summary['bleaching_values'] > 1).sum():,}")
    print("\nMost repeated sample IDs:")
    print(sample_summary.sort_values("rows", ascending=False).head(10).to_string())

    sample_summary.to_csv(OUTPUT_ROOT / "duplicate_sample_audit.csv")

    # inspect conflicting bleaching measurements within sampling events
    conflicting_ids = sample_summary.index[sample_summary["bleaching_values"] > 1]

    columns = [
        "Sample_ID", "Site_ID", "Data_Source", "Date",
        "Depth_m", "Substrate_Name", "Percent_Cover",
        "Bleaching_Level", "Percent_Bleaching"
    ]

    conflicts = df[df["Sample_ID"].isin(conflicting_ids)]

    print("\nCONFLICTING BLEACHING MEASUREMENTS")
    print(conflicts[columns].sort_values("Sample_ID").to_string(index=False))

    # identify the sources and structure of repeated samples
    print("\nREPEATED SAMPLES BY DATA SOURCE")
    repeated = df[df["Sample_ID"].isin(sample_summary.index)]
    print(repeated.groupby("Data_Source").agg(
        rows=("Sample_ID", "size"),
        unique_samples=("Sample_ID", "nunique")
    ).to_string())

    print("\nEXACT DUPLICATE ROWS")
    print(f"Fully identical rows: {df.duplicated().sum():,}")

    conflicts[columns].to_csv(OUTPUT_ROOT / "conflicting_samples.csv", index=False)

    print(f"\nSaved audit summaries to: {OUTPUT_ROOT}")



if __name__ == "__main__":
    main()
