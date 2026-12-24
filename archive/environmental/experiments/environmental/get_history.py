
"""Download daily NOAA Coral Reef Watch measurements for reef survey sites."""

import argparse
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "outputs/environmental"
BASE_URL = "https://oceanwatch.pifsc.noaa.gov/erddap/griddap"

WINDOW_DAYS = 90
MAX_DISTANCE_KM = 5.0

PRODUCTS = {
    "sst": ("CRW_sst_v3_1", "analysed_sst"),
    "sst_anomaly": ("CRW_sst_anom_v1_0", "sea_surface_temperature_anomaly"),
    "hotspot": ("CRW_hs_v1_0", "hotspot"),
    "dhw": ("CRW_dhw_v1_0", "degree_heating_week")
}


def distance_km(lat1, lon1, lat2, lon2):
    """Calculate great-circle distance in kilometers."""
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def fetch_history(session, dataset, variable, start, end, latitude, longitude):
    """Retrieve daily satellite measurements at a validated grid cell."""
    query = (
        f"{variable}[({start}T12:00:00Z):1:({end}T12:00:00Z)]"
        f"[({latitude})][({longitude})]"
    )

    response = session.get(f"{BASE_URL}/{dataset}.csv", params=query, timeout=120)
    response.raise_for_status()

    df = pd.read_csv(StringIO(response.text), skiprows=[1])
    df["date"] = pd.to_datetime(df["time"], utc=True).dt.tz_localize(None).dt.normalize()
    df[variable] = pd.to_numeric(df[variable], errors="coerce")

    return df[["date", variable]].rename(columns={variable: dataset})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Overwrite existing downloaded history")
    args = parser.parse_args()

    output = DATA_ROOT / "site_thermal_history.csv"

    if output.exists() and not args.force:
        print(f"Existing thermal history preserved: {output}")
        print("Use --force only if you intentionally want to download it again.")
        return

    sites = pd.read_csv(DATA_ROOT / "test_site_conditions_filled.csv")
    histories = []
    failures = []

    with requests.Session() as session:
        for site in tqdm(sites.itertuples(index=False), total=len(sites), desc="Fetching thermal histories"):
            survey_date = pd.Timestamp(site.date).normalize()
            start = (survey_date - pd.Timedelta(days=WINDOW_DAYS - 1)).strftime("%Y-%m-%d")
            end = survey_date.strftime("%Y-%m-%d")

            distance = distance_km(
                site.latitude, site.longitude % 360,
                site.grid_latitude, site.grid_longitude
            )

            if not np.isfinite(distance) or distance > MAX_DISTANCE_KM:
                failures.append((site.site, f"Invalid grid distance: {distance:.2f} km"))
                continue

            try:
                history = None

                for name, (dataset, variable) in PRODUCTS.items():
                    part = fetch_history(session, dataset, variable, start, end, site.grid_latitude, site.grid_longitude)
                    part = part.rename(columns={dataset: name})
                    history = part if history is None else history.merge(part, on="date", how="outer", validate="one_to_one")

                history = history.sort_values("date")

                if len(history) != WINDOW_DAYS or history["date"].nunique() != WINDOW_DAYS:
                    raise ValueError(f"Expected {WINDOW_DAYS} daily measurements")

                if any(history[name].notna().sum() == 0 for name in PRODUCTS):
                    raise ValueError("One or more products have no valid data")

                history["site"] = site.site
                history["survey_date"] = end
                histories.append(history)

            except (requests.RequestException, ValueError, KeyError, IndexError) as exc:
                failures.append((site.site, str(exc)))
                print(f"\n{site.site}: {exc}", flush=True)

    if histories:
        result = pd.concat(histories, ignore_index=True)
        result.to_csv(output, index=False)
        print(f"\nSaved {len(result):,} daily records across {len(histories)} sites: {output}")

    if failures:
        print("\nFailed sites:")
        for site, error in failures:
            print(f"{site}: {error}")


if __name__ == "__main__":
    main()
