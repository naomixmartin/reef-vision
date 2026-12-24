
"""Convert global coral bleaching records into sampling-event observations."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data/raw/global_bleaching"
OUTPUT_ROOT = ROOT / "outputs/environmental/global_bleaching"


def main():
    df = pd.read_csv(DATA_ROOT / "global_bleaching_environmental.csv", na_values=["nd", "ND", ""], low_memory=False)

    df["Percent_Bleaching"] = pd.to_numeric(df["Percent_Bleaching"], errors="coerce")
    df["Percent_Cover"] = pd.to_numeric(df["Percent_Cover"], errors="coerce")
    df["Date_Year"] = pd.to_numeric(df["Date_Year"], errors="coerce")

    # identify sampling events with conflicting bleaching percentages
    counts = df.groupby("Sample_ID")["Percent_Bleaching"].nunique(dropna=True)
    conflicting_ids = counts[counts > 1].index

    conflicts = df[df["Sample_ID"].isin(conflicting_ids)].copy()
    clean = df[~df["Sample_ID"].isin(conflicting_ids)].copy()

    # preserve substrate measurements as separate columns
    substrate = clean.dropna(subset=["Substrate_Name"]).pivot_table(
        index="Sample_ID",
        columns="Substrate_Name",
        values="Percent_Cover",
        aggfunc="first"
    )
    substrate.columns = ["cover_" + str(col).lower().replace(" ", "_") for col in substrate.columns]
    substrate = substrate.reset_index()

    # collapse repeated substrate rows into one sampling-event record
    events = clean.drop(columns=["Substrate_Name", "Percent_Cover"]).groupby("Sample_ID", as_index=False).first()
    events = events.merge(substrate, on="Sample_ID", how="left", validate="one_to_one")

    # retain observations with usable bleaching percentages and dates
    events = events[
        events["Percent_Bleaching"].between(0, 100)
        & events["Date_Year"].notna()
        & events["Site_ID"].notna()
    ].copy()

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    events.to_csv(OUTPUT_ROOT / "sampling_events.csv", index=False)
    conflicts.to_csv(OUTPUT_ROOT / "conflicting_samples.csv", index=False)

    site_years = events.groupby("Site_ID")["Date_Year"].nunique()

    print("\nLONGITUDINAL DATASET")
    print(f"Original rows: {len(df):,}")
    print(f"Conflicting samples excluded: {len(conflicting_ids):,}")
    print(f"Usable sampling events: {len(events):,}")
    print(f"Unique reef sites: {events['Site_ID'].nunique():,}")
    print(f"Sites observed in >=2 years: {(site_years >= 2).sum():,}")
    print(f"Sites observed in >=3 years: {(site_years >= 3).sum():,}")

    print("\nSubstrate columns:")
    print(substrate.columns.tolist())

    print(f"\nSaved: {OUTPUT_ROOT / 'sampling_events.csv'}")


if __name__ == "__main__":
    main()
