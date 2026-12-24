
"""Fill missing NOAA conditions using valid ocean grid cells within 5 km."""

from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "outputs/environmental"
BASE_URL = "https://oceanwatch.pifsc.noaa.gov/erddap/griddap"

MAX_DISTANCE_KM = 5.0
SEARCH_RADIUS = 0.15

PRODUCTS = {
    "sst": ("CRW_sst_v3_1", "analysed_sst"),
    "dhw": ("CRW_dhw_v1_0", "degree_heating_week")
}


def distance_km(lat1, lon1, lat2, lon2):
    """Calculate great-circle distance in kilometers."""
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def fetch_region(session, dataset, variable, date, latitude, longitude):
    """Retrieve a small NOAA satellite grid around the reef."""
    query = (
        f"{variable}[({date}T12:00:00Z)]"
        f"[({latitude-SEARCH_RADIUS:.4f}):({latitude+SEARCH_RADIUS:.4f})]"
        f"[({longitude-SEARCH_RADIUS:.4f}):({longitude+SEARCH_RADIUS:.4f})]"
    )

    response = session.get(f"{BASE_URL}/{dataset}.csv", params=query, timeout=90)
    response.raise_for_status()

    data = pd.read_csv(StringIO(response.text), skiprows=[1])
    data[variable] = pd.to_numeric(data[variable], errors="coerce")
    return data[["latitude", "longitude", variable]].rename(columns={variable: dataset})


def main():
    df = pd.read_csv(DATA_ROOT / "test_site_conditions.csv")
    df["substituted"] = False
    df["grid_distance_km"] = np.nan

    missing = df[df[["sst", "dhw"]].isna().any(axis=1)]
    print(f"Sites requiring repair: {len(missing)}")

    with requests.Session() as session:
        for index, site in tqdm(missing.iterrows(), total=len(missing), desc="Repairing conditions"):
            date = str(site["date"])[:10]
            latitude = float(site["latitude"])
            longitude = float(site["longitude"]) % 360

            try:
                grids = []

                for name, (dataset, variable) in PRODUCTS.items():
                    grid = fetch_region(session, dataset, variable, date, latitude, longitude)
                    grids.append(grid.rename(columns={dataset: name}))

                candidates = grids[0].merge(grids[1], on=["latitude", "longitude"]).dropna()

                if candidates.empty:
                    print(f"{site['site']}: no valid nearby ocean cells")
                    continue

                candidates["distance_km"] = distance_km(
                    latitude, longitude, candidates["latitude"], candidates["longitude"]
                )
                nearest = candidates.loc[candidates["distance_km"].idxmin()]

                if nearest["distance_km"] > MAX_DISTANCE_KM:
                    print(f"{site['site']}: nearest cell is {nearest['distance_km']:.2f} km away; skipping")
                    continue

                df.loc[index, "sst"] = nearest["sst"]
                df.loc[index, "dhw"] = nearest["dhw"]
                df.loc[index, "grid_latitude"] = nearest["latitude"]
                df.loc[index, "grid_longitude"] = nearest["longitude"]
                df.loc[index, "grid_distance_km"] = nearest["distance_km"]
                df.loc[index, "substituted"] = True

                print(
                    f"{site['site']}: distance={nearest['distance_km']:.2f} km | "
                    f"SST={nearest['sst']:.2f}°C | DHW={nearest['dhw']:.2f}"
                )

            except (requests.RequestException, ValueError, KeyError, IndexError) as exc:
                print(f"{site['site']}: FAILED — {exc}")

    output = DATA_ROOT / "test_site_conditions_filled.csv"
    df.to_csv(output, index=False)

    print(f"\nSST coverage: {df['sst'].notna().sum()}/{len(df)}")
    print(f"DHW coverage: {df['dhw'].notna().sum()}/{len(df)}")
    print(f"Substituted sites: {df['substituted'].sum()}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
