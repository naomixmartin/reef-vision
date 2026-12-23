
"""Retrieve historical SST and DHW for NOAA reef observations."""

from io import StringIO
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests
from tqdm.auto import tqdm


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "outputs/environmental"
BASE_URL = "https://oceanwatch.pifsc.noaa.gov/erddap/griddap"

PRODUCTS = {
    "sst": ("CRW_sst_v3_1", "analysed_sst"),
    "dhw": ("CRW_dhw_v1_0", "degree_heating_week")
}


def grid_center(value, minimum):
    """Find the nearest center of NOAA's 0.05-degree grid."""
    return round(minimum + round((value - minimum) / 0.05) * 0.05, 3)


def fetch_product(session, dataset, variable, date, latitude, longitude):
    """Retrieve one historical ocean-condition measurement."""
    timestamp = f"{date}T12:00:00Z"
    query = f"{variable}[({timestamp})][({latitude})][({longitude})]"
    url = f"{BASE_URL}/{dataset}.csv?{quote(query, safe='[]():')}"

    response = session.get(url, timeout=60)
    response.raise_for_status()

    data = pd.read_csv(StringIO(response.text), skiprows=[1])
    if data.empty:
        return float("nan")

    return float(data.iloc[0][variable])


def main():
    observations = pd.read_csv(OUTPUT_ROOT / "test_site_observations.csv")
    records = []

    with requests.Session() as session:
        for site in tqdm(observations.itertuples(index=False), total=len(observations), desc="Fetching ocean conditions"):
            record = site._asdict()
            date = str(site.date)[:10]
            latitude = grid_center(float(site.latitude), -89.975)
            longitude = grid_center(float(site.longitude) % 360, 0.025)

            record["grid_latitude"] = latitude
            record["grid_longitude"] = longitude

            for name, (dataset, variable) in PRODUCTS.items():
                try:
                    record[name] = fetch_product(session, dataset, variable, date, latitude, longitude)
                    record[f"{name}_error"] = ""
                except (requests.RequestException, ValueError, KeyError, IndexError) as exc:
                    record[name] = float("nan")
                    record[f"{name}_error"] = str(exc)
                    print(f"\nFailed {name} for {site.site}: {exc}", flush=True)

            records.append(record)

    result = pd.DataFrame(records)
    output_path = OUTPUT_ROOT / "test_site_conditions.csv"
    result.to_csv(output_path, index=False)

    print("\nENVIRONMENTAL DATA SUMMARY")
    print(f"Sites: {len(result)}")
    print(f"SST measurements: {result['sst'].notna().sum()}")
    print(f"DHW measurements: {result['dhw'].notna().sum()}")

    print("\nDHW summary:")
    print(result["dhw"].describe())

    print("\nSite observations:")
    print(result[["site", "date", "coral_points", "bleaching_prevalence", "sst", "dhw"]].to_string(index=False))

    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
