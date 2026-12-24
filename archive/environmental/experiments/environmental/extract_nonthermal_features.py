"""Extract all nonthermal site features from saved PAR, chlorophyll, wind and wave series.

Products with inadequate observations remain NaN. Existing thermal data is untouched.
"""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "outputs/environmental"

# Minimum numbers of valid independent records required for summaries.
THRESHOLDS = {
    "par": (30, 10),
    "chlorophyll": (3, 2),
    "wave_height": (30, 10),
    "wave_period": (30, 10),
    "wind_speed": (30, 10),
}


def summarize(data, name, survey_date):
    """Compute summaries on observed dates only, without interpolation."""
    counts = {f"{name}_valid_90d": int(data.value.notna().sum())}
    vals = data.dropna(subset=["value"]).copy()
    recent = vals[vals.date >= survey_date - pd.Timedelta(days=29)]
    counts[f"{name}_valid_30d"] = len(recent)
    minimum90, minimum30 = THRESHOLDS[name]
    for days, sample, minimum in [(90, vals, minimum90), (30, recent, minimum30)]:
        enough = len(sample) >= minimum
        counts[f"{name}_mean_{days}d"] = sample.value.mean() if enough else np.nan
        counts[f"{name}_max_{days}d"] = sample.value.max() if enough else np.nan
        counts[f"{name}_std_{days}d"] = sample.value.std() if enough and len(sample) >= 2 else np.nan
    return counts


def main():
    history = pd.read_csv(DATA_ROOT / "site_nonthermal_history.csv")
    coverage = pd.read_csv(DATA_ROOT / "site_nonthermal_coverage.csv")
    history["date"] = pd.to_datetime(history["date"])
    history["survey_date"] = pd.to_datetime(history["survey_date"])
    coverage["survey_date"] = pd.to_datetime(coverage["survey_date"])
    history["value"] = pd.to_numeric(history["value"], errors="coerce")

    # Derive wind speed only where u and v exist at the same site and time.
    winds = history[history["product"].isin(["wind_u", "wind_v"])]
    wind_speed = pd.DataFrame()
    if not winds.empty:
        pivot = winds.pivot_table(index=["site", "survey_date", "date"], columns="product", values="value", aggfunc="first")
        if {"wind_u", "wind_v"}.issubset(pivot.columns):
            pivot = pivot.dropna(subset=["wind_u", "wind_v"])
            wind_speed = pivot.assign(value=np.hypot(pivot.wind_u, pivot.wind_v)).reset_index()
            wind_speed["product"] = "wind_speed"
    if not wind_speed.empty:
        history = pd.concat([history, wind_speed], ignore_index=True)

    records = []
    sites = coverage[["site", "survey_date"]].drop_duplicates().sort_values(["survey_date", "site"])
    for site in sites.itertuples(index=False):
        record = {"site": site.site, "date": site.survey_date.strftime("%Y-%m-%d")}
        for name in THRESHOLDS:
            subset = history[(history.site == site.site) & (history.survey_date == site.survey_date) & (history["product"] == name)]
            record.update(summarize(subset, name, site.survey_date))
        records.append(record)

    df = pd.DataFrame(records)
    output = DATA_ROOT / "site_nonthermal_features.csv"
    df.to_csv(output, index=False)
    print(f"Sites: {len(df)}")
    print("\nFEATURE COVERAGE")
    cols = [x for x in df.columns if x.endswith("_mean_90d") or x.endswith("_mean_30d")]
    print(df[cols].notna().sum().to_string())
    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
