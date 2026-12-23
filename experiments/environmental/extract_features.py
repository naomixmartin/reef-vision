
"""Extract thermal exposure features from daily NOAA Coral Reef Watch histories."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "outputs/environmental"

VARIABLES = ["sst", "sst_anomaly", "hotspot", "dhw"]
WINDOWS = [7, 14, 30, 90]
MAX_DISTANCE_KM = 5.0


def trend(series):
    """Fit a linear trend using valid daily observations, in units per day."""
    values = series.to_numpy(dtype=float)
    x = np.arange(len(values))
    valid = np.isfinite(values)

    if valid.sum() < 2:
        return np.nan

    return float(np.polyfit(x[valid], values[valid], 1)[0])


def longest_run(condition):
    """Return the longest consecutive run of True values."""
    longest = current = 0

    for active in condition:
        current = current + 1 if active else 0
        longest = max(longest, current)

    return longest


def count_episodes(condition):
    """Count separate consecutive runs of True values."""
    episodes = 0
    previous = False

    for active in condition:
        if active and not previous:
            episodes += 1
        previous = active

    return episodes


def days_since_peak(series):
    """Count days since the most recent occurrence of the maximum value."""
    if series.notna().sum() == 0:
        return np.nan

    peak = series.max()
    positions = np.flatnonzero(series.eq(peak).to_numpy())
    return len(series) - 1 - int(positions[-1])


def count_threshold(series, threshold):
    """Count valid days meeting a threshold."""
    if series.notna().sum() == 0:
        return np.nan

    return int(series.ge(threshold).sum())


def sum_positive(series):
    """Sum positive daily values, ignoring missing measurements."""
    if series.notna().sum() == 0:
        return np.nan

    return float(series.clip(lower=0).sum())


def extract_site_features(history, survey_date):
    """Extract intensity, duration, variability, accumulation and timing features."""
    start = survey_date - pd.Timedelta(days=89)
    dates = pd.date_range(start, survey_date, freq="D")

    history = history.set_index("date").reindex(dates)
    features = {}

    # summarize the four NOAA variables across multiple historical windows
    for variable in VARIABLES:
        series = history[variable]

        features[f"{variable}_survey"] = series.iloc[-1]
        features[f"{variable}_valid_days_90d"] = int(series.notna().sum())

        for days in WINDOWS:
            window = series.iloc[-days:]

            features[f"{variable}_mean_{days}d"] = window.mean()
            features[f"{variable}_max_{days}d"] = window.max()

        features[f"{variable}_min_90d"] = series.min()
        features[f"{variable}_std_90d"] = series.std()
        features[f"{variable}_range_90d"] = series.max() - series.min()
        features[f"{variable}_trend_90d"] = trend(series)
        features[f"{variable}_days_since_peak"] = days_since_peak(series)

    # temperature variability and warming/cooling
    sst = history["sst"]
    features["sst_change_90d"] = sst.iloc[-1] - sst.iloc[0]
    features["sst_anomaly_change_90d"] = history["sst_anomaly"].iloc[-1] - history["sst_anomaly"].iloc[0]

    # anomalously warm conditions
    anomaly = history["sst_anomaly"]

    for days in [30, 90]:
        window = anomaly.iloc[-days:]
        features[f"positive_anomaly_sum_{days}d"] = sum_positive(window)
        features[f"positive_anomaly_days_{days}d"] = count_threshold(window, 0.000001)

    features["positive_anomaly_longest_run_90d"] = longest_run(anomaly.gt(0).fillna(False))
    features["positive_anomaly_episodes_90d"] = count_episodes(anomaly.gt(0).fillna(False))

    # instantaneous heat stress and sustained hot periods
    hotspot = history["hotspot"]

    for days in [30, 90]:
        window = hotspot.iloc[-days:]
        features[f"hotspot_sum_{days}d"] = sum_positive(window)
        features[f"hotspot_days_ge0_5_{days}d"] = count_threshold(window, 0.5)
        features[f"hotspot_days_ge1_{days}d"] = count_threshold(window, 1.0)

    features["hotspot_longest_run_ge1_90d"] = longest_run(hotspot.ge(1).fillna(False))
    features["hotspot_episodes_ge1_90d"] = count_episodes(hotspot.ge(1).fillna(False))

    # accumulated thermal stress
    dhw = history["dhw"]

    for days in [30, 90]:
        window = dhw.iloc[-days:]

        for threshold in [1, 2, 4, 8]:
            features[f"dhw_days_ge{threshold}_{days}d"] = count_threshold(window, threshold)

    features["dhw_change_90d"] = dhw.iloc[-1] - dhw.iloc[0]
    features["dhw_longest_run_ge4_90d"] = longest_run(dhw.ge(4).fillna(False))
    features["dhw_longest_run_ge8_90d"] = longest_run(dhw.ge(8).fillna(False))
    features["dhw_episodes_ge4_90d"] = count_episodes(dhw.ge(4).fillna(False))
    features["dhw_episodes_ge8_90d"] = count_episodes(dhw.ge(8).fillna(False))

    # overall completeness for the historical window
    features["complete_days_90d"] = int(history[VARIABLES].notna().all(axis=1).sum())

    return features


def main():
    history = pd.read_csv(DATA_ROOT / "site_thermal_history.csv")
    conditions = pd.read_csv(DATA_ROOT / "test_site_conditions_filled.csv")

    history["date"] = pd.to_datetime(history["date"]).dt.normalize()
    history["survey_date"] = pd.to_datetime(history["survey_date"]).dt.normalize()
    conditions["date"] = pd.to_datetime(conditions["date"]).dt.normalize()

    if history.duplicated(["site", "survey_date", "date"]).any():
        raise ValueError("Duplicate daily observations detected")

    metadata = conditions.set_index(["site", "date"])
    records = []

    for (site, survey_date), group in history.groupby(["site", "survey_date"]):
        if (site, survey_date) not in metadata.index:
            raise ValueError(f"Missing metadata for {site} on {survey_date.date()}")

        info = metadata.loc[(site, survey_date)]
        if pd.isna(info["grid_distance_km"]):
            latitude1, longitude1 = float(info["latitude"]), float(info["longitude"]) % 360
            latitude2, longitude2 = float(info["grid_latitude"]), float(info["grid_longitude"])
            dlat, dlon = np.radians(latitude2 - latitude1), np.radians(longitude2 - longitude1)
            a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(latitude1)) * np.cos(np.radians(latitude2)) * np.sin(dlon / 2) ** 2
            distance = 12742 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
        else:
            distance = float(info["grid_distance_km"])

        if distance > MAX_DISTANCE_KM:
            raise ValueError(f"{site}: satellite cell exceeds 5 km ({distance:.2f} km)")

        record = {
            "site": site,
            "date": survey_date.strftime("%Y-%m-%d"),
            "latitude": info["latitude"],
            "longitude": info["longitude"],
            "grid_latitude": info["grid_latitude"],
            "grid_longitude": info["grid_longitude"],
            "grid_distance_km": distance,
            "substituted": info["substituted"]
        }

        record.update(extract_site_features(group.copy(), survey_date))
        records.append(record)

    result = pd.DataFrame(records).sort_values(["date", "site"])

    expected = conditions[["site", "date"]].drop_duplicates()
    if len(result) != len(expected):
        raise ValueError(f"Expected {len(expected)} site/date observations, got {len(result)}")

    output = DATA_ROOT / "site_thermal_features.csv"
    result.to_csv(output, index=False)

    metadata_columns = [
        "site", "date", "latitude", "longitude",
        "grid_latitude", "grid_longitude",
        "grid_distance_km", "substituted"
    ]
    feature_columns = [col for col in result if col not in metadata_columns]
    quality_columns = [col for col in feature_columns if "valid_days" in col or "complete_days" in col]

    print("\nTHERMAL FEATURE EXTRACTION")
    print(f"Sites processed: {len(result)}")
    print(f"Environmental features: {len(feature_columns) - len(quality_columns)}")
    print(f"Data-quality metrics: {len(quality_columns)}")
    print(f"Missing feature values: {result[feature_columns].isna().sum().sum()}")

    print("\nDaily data coverage:")
    print(result[["site", "complete_days_90d"]].to_string(index=False))

    print("\nSelected features:")
    print(result[[
        "site", "sst_survey", "sst_anomaly_mean_90d",
        "hotspot_days_ge1_90d", "dhw_survey",
        "dhw_max_90d", "dhw_days_since_peak"
    ]].to_string(index=False))

    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
