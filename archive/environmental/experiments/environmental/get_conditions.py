
"""Retrieve NOAA ocean conditions and validate reef-to-satellite grid distances."""

from io import StringIO
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "outputs/environmental"
BASE_URL = "https://oceanwatch.pifsc.noaa.gov/erddap/griddap"
MAX_DISTANCE_KM = 5.0

PRODUCTS = {
    "sst": ("CRW_sst_v3_1", "analysed_sst"),
    "dhw": ("CRW_dhw_v1_0", "degree_heating_week")
}


def grid_center(value, minimum):
    """Find the nearest center of NOAA's 0.05-degree grid."""
    return round(minimum + round((value - minimum) / 0.05) * 0.05, 3)


def distance_km(lat1, lon1, lat2, lon2):
    """Calculate great-circle distance using the Haversine formula."""
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2
    a += np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def fetch_product(session, dataset, variable, date, latitude, longitude):
    """Retrieve one NOAA measurement and its actual satellite grid coordinates."""
    timestamp = f"{date}T12:00:00Z"
    query = f"{variable}[({timestamp})][({latitude})][({longitude})]"
    url = f"{BASE_URL}/{dataset}.csv?{quote(query, safe='[]():')}"

    response = session.get(url, timeout=60)
    response.raise_for_status()

    data = pd.read_csv(StringIO(response.text), skiprows=[1])
    if data.empty:
        return float("nan"), float("nan"), float("nan")

    return (
        float(data.iloc[0][variable]),
        float(data.iloc[0]["latitude"]),
        float(data.iloc[0]["longitude"])
    )


def main():
    observations = pd.read_csv(OUTPUT_ROOT / "test_site_observations.csv")
    records = []

    with requests.Session() as session:
        for site in tqdm(observations.itertuples(index=False), total=len(observations), desc="Fetching ocean conditions"):
            record = site._asdict()
            date = str(site.date)[:10]

            grid_latitude = grid_center(float(site.latitude), -89.975)
            grid_longitude = grid_center(float(site.longitude) % 360, 0.025)

            record["grid_latitude"] = grid_latitude
            record["grid_longitude"] = grid_longitude
            record["grid_distance_km"] = float("nan")
            record["substituted"] = False

            for name, (dataset, variable) in PRODUCTS.items():
                try:
                    value, actual_lat, actual_lon = fetch_product(
                        session, dataset, variable, date, grid_latitude, grid_longitude
                    )

                    distance = distance_km(
                        float(site.latitude), float(site.longitude) % 360,
                        actual_lat, actual_lon
                    )

                    if distance > MAX_DISTANCE_KM:
                        raise ValueError(f"Grid cell {distance:.2f} km away exceeds 5 km threshold")

                    record[name] = value
                    record["grid_latitude"] = actual_lat
                    record["grid_longitude"] = actual_lon
                    record["grid_distance_km"] = distance
                    record[f"{name}_error"] = ""

                except (requests.RequestException, ValueError, KeyError, IndexError) as exc:
                    record[name] = float("nan")
                    record[f"{name}_error"] = str(exc)
                    print(f"\nFailed {name} for {site.site}: {exc}", flush=True)

            records.append(record)

    result = pd.DataFrame(records)
    output = OUTPUT_ROOT / "test_site_conditions.csv"
    result.to_csv(output, index=False)

    print("\nENVIRONMENTAL DATA SUMMARY")
    print(f"Sites: {len(result)}")
    print(f"SST measurements: {result['sst'].notna().sum()}")
    print(f"DHW measurements: {result['dhw'].notna().sum()}")
    print(f"Grid matches within 5 km: {result['grid_distance_km'].le(MAX_DISTANCE_KM).sum()}")
    print(f"Maximum grid distance: {result['grid_distance_km'].max():.2f} km")
    print(f"Mean grid distance: {result['grid_distance_km'].mean():.2f} km")

    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
