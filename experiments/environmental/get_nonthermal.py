"""Retrieve nonthermal environmental time series, reusing earlier downloads.

Usage: python experiments/environmental/get_nonthermal.py
       python experiments/environmental/get_nonthermal.py --products wave wind
       python experiments/environmental/get_nonthermal.py --force --products par

Caveat: PacIOOS wave/WRF archives are *model forecast archives*, not direct reef
measurements or independently verified hindcasts. Wave grids may be masked near
shore; unavailable sites are retained as missing. No spatial substitution.
"""

import argparse
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "outputs/environmental"
HISTORY_FILE = DATA_ROOT / "site_nonthermal_history.csv"
COVERAGE_FILE = DATA_ROOT / "site_nonthermal_coverage.csv"
WINDOW_DAYS = 90
MAX_DISTANCE_KM = 5.0

# Data sources and remote variable names. Model datasets use hourly time steps;
# a stride of 24 samples roughly once per day, with actual timestamps retained.
SOURCES = {
    "par": ("https://oceanwatch.pifsc.noaa.gov/erddap/griddap", "aqua_par_1d_2018_0", "par", False, 1),
    "chlorophyll": ("https://oceanwatch.pifsc.noaa.gov/erddap/griddap", "aqua_chla_8d_2018_0", "chlor_a", False, 1),
    "wave_height": ("https://pae-paha.pacioos.hawaii.edu/erddap/griddap", None, "Thgt", True, 24),
    "wave_period": ("https://pae-paha.pacioos.hawaii.edu/erddap/griddap", None, "Tper", True, 24),
    "wind_u": ("https://upwell.pfeg.noaa.gov/erddap/griddap", "wrf_hi", "Uwind", False, 24),
    "wind_v": ("https://upwell.pfeg.noaa.gov/erddap/griddap", "wrf_hi", "Vwind", False, 24),
}
GROUPS = {
    "par": ["par"], "chlorophyll": ["chlorophyll"],
    "wave": ["wave_height", "wave_period"], "wind": ["wind_u", "wind_v"]
}


def distance_km(lat1, lon1, lat2, lon2):
    """Haversine distance with wrapped longitude differences."""
    a = np.sin(np.radians(lat2 - lat1) / 2) ** 2
    a += np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(np.radians((lon2 - lon1 + 180) % 360 - 180) / 2) ** 2
    return float(12742 * np.arcsin(np.sqrt(np.clip(a, 0, 1))))


def source_for(site, product):
    """Resolve dataset and coordinate convention, or explain absent coverage."""
    base, dataset, variable, has_depth, stride = SOURCES[product]
    latitude = float(site.latitude)
    lon360 = float(site.longitude) % 360
    lon180 = (lon360 + 180) % 360 - 180

    if product.startswith("wave_"):
        if 18 <= latitude <= 23 and 199 <= lon360 <= 206:
            dataset = "ww3_hawaii"
        elif 22 <= latitude <= 27 and 190 <= lon360 <= 198.5:
            dataset = "ww3_nwhi"
        else:
            return None, "outside regional wave model domain"
        longitude = lon360
    elif product.startswith("wind_"):
        if not (16.755 <= latitude <= 24.29 and -164.47 <= lon180 <= -151.75):
            return None, "outside regional wind model domain"
        longitude = lon180
    else:
        longitude = lon360
    return (base, dataset, variable, has_depth, stride, latitude, longitude), None


def fetch(session, source, start, end):
    """Download one small point time-series from ERDDAP."""
    base, dataset, variable, has_depth, stride, lat, lon = source
    query = f"{variable}[({start}T12:00:00Z):{stride}:({end}T12:00:00Z)]"
    if has_depth:
        query += "[(0.0)]"
    query += f"[({lat})][({lon})]"
    response = session.get(f"{base}/{dataset}.csv", params=query, timeout=150)
    response.raise_for_status()
    data = pd.read_csv(StringIO(response.text), skiprows=[1])
    if data.empty:
        raise ValueError("empty ERDDAP response")
    for col in [variable, "latitude", "longitude"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data["date"] = pd.to_datetime(data["time"], utc=True).dt.strftime("%Y-%m-%d")
    return data[["date", "latitude", "longitude", variable]].rename(columns={variable: "value"})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--products", nargs="+", choices=list(GROUPS), default=list(GROUPS), help="Product groups to retrieve")
    parser.add_argument("--force", action="store_true", help="Refetch selected products even if already saved")
    args = parser.parse_args()
    requested = [name for group in args.products for name in GROUPS[group]]

    sites = pd.read_csv(DATA_ROOT / "test_site_conditions_filled.csv")
    sites = sites[pd.to_datetime(sites["date"]).dt.year == 2019].copy()
    old_history = pd.read_csv(HISTORY_FILE) if HISTORY_FILE.exists() else pd.DataFrame()
    old_coverage = pd.read_csv(COVERAGE_FILE) if COVERAGE_FILE.exists() else pd.DataFrame()
    histories, coverage = [], []

    with requests.Session() as session:
        for site in tqdm(sites.itertuples(index=False), total=len(sites), desc="Retrieving nonthermal data"):
            survey = pd.Timestamp(site.date).normalize()
            start = (survey - pd.Timedelta(days=WINDOW_DAYS - 1)).strftime("%Y-%m-%d")
            end = survey.strftime("%Y-%m-%d")
            for product in requested:
                key = (site.site, end, product)
                if not args.force and not old_coverage.empty:
                    cached = old_coverage.loc[(old_coverage["site"] == key[0]) & (old_coverage["survey_date"] == key[1]) & (old_coverage["product"] == key[2])]
                    if not cached.empty:
                        continue

                row = {"site": site.site, "survey_date": end, "product": product,
                       "reef_latitude": float(site.latitude), "reef_longitude": float(site.longitude) % 360,
                       "grid_latitude": np.nan, "grid_longitude": np.nan, "grid_distance_km": np.nan,
                       "records": 0, "valid_records": 0, "status": "failed", "dataset": ""}
                source, error = source_for(site, product)
                if error:
                    row["status"] = "out_of_domain"
                    coverage.append(row)
                    continue
                row["dataset"] = source[1]
                try:
                    data = fetch(session, source, start, end)
                    lat, lon = float(data.iloc[0]["latitude"]), float(data.iloc[0]["longitude"])
                    distance = distance_km(site.latitude, site.longitude, lat, lon)
                    row.update(grid_latitude=lat, grid_longitude=lon, grid_distance_km=distance,
                               records=len(data), valid_records=int(data["value"].notna().sum()))
                    if distance > MAX_DISTANCE_KM:
                        row["status"] = "distance_exceeded"
                    elif row["valid_records"] == 0:
                        row["status"] = "no_valid_data"
                    else:
                        row["status"] = "ok"
                        data["site"] = site.site
                        data["survey_date"] = end
                        data["product"] = product
                        data["grid_distance_km"] = distance
                        histories.append(data)
                except (requests.RequestException, ValueError, KeyError, IndexError) as exc:
                    row["status"] = f"error: {exc}"
                coverage.append(row)

    # Merge first; replace selected site/product combinations only where actually refetched.
    new_coverage = pd.DataFrame(coverage)
    if not new_coverage.empty:
        if not old_coverage.empty:
            old_coverage = old_coverage.copy()
            old_coverage["_key"] = list(zip(old_coverage["site"], old_coverage["survey_date"], old_coverage["product"]))
            replaced = set(zip(new_coverage["site"], new_coverage["survey_date"], new_coverage["product"]))
            old_coverage = old_coverage[~old_coverage["_key"].isin(replaced)].drop(columns="_key")
        final_coverage = pd.concat([old_coverage, new_coverage], ignore_index=True)
    else:
        final_coverage = old_coverage

    if histories:
        new_history = pd.concat(histories, ignore_index=True)
    else:
        new_history = pd.DataFrame()
    # Preserve existing valid records if a forced refresh fails; only replace keys with newly downloaded data.
    if not old_history.empty and not new_history.empty:
        replaced = set(zip(new_history["site"], new_history["survey_date"], new_history["product"]))
        old_keys = list(zip(old_history["site"], old_history["survey_date"], old_history["product"]))
        old_history = old_history[[key not in replaced for key in old_keys]]
    final_history = pd.concat([old_history, new_history], ignore_index=True)

    if not final_history.empty:
        final_history.to_csv(HISTORY_FILE, index=False)
    if not final_coverage.empty:
        final_coverage.to_csv(COVERAGE_FILE, index=False)

    print("\nNONTHERMAL COVERAGE")
    for name, group in final_coverage.groupby("product"):
        valid = group[group.status == "ok"]
        print(f"{name:14s}: {len(valid):2d}/{len(group):2d} sites; {valid.valid_records.sum():,} valid records")
    failures = final_coverage[final_coverage.status != "ok"]
    if not failures.empty:
        print("\nUnavailable or missing:")
        print(failures[["site", "product", "status"]].to_string(index=False))
    print(f"\nSaved: {HISTORY_FILE}\nSaved: {COVERAGE_FILE}")


if __name__ == "__main__":
    main()
