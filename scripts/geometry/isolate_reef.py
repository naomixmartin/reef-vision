import argparse
import json
from pathlib import Path
from time import perf_counter

import open3d as o3d

from reefvision.geometry.io import load_mesh
from reefvision.geometry.seabed_segmentation import isolate_reef


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data/processed/C5/segmented/reference_2019"
OUTPUT = ROOT / "data/processed/C5/isolated/reference_2019"

YEARS = [2019, 2020, 2022]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", nargs="+", type=int, choices=YEARS, default=YEARS)
    args = parser.parse_args()

    OUTPUT.mkdir(parents=True, exist_ok=True)

    for year in sorted(set(args.years)):
        print(f"\nIsolating reef: {year}", flush=True)

        mesh = load_mesh(INPUT / f"C5_{year}_to_2019_reef.ply")

        start = perf_counter()
        result = isolate_reef(mesh)
        runtime = perf_counter() - start

        metadata = {
            "year": year,
            "component_count": result["component_count"],
            "original_triangles": len(mesh.triangles),
            "reef_triangles": len(result["reef"].triangles),
            "debris_triangles": len(result["debris"].triangles),
            "reef_area": result["reef_area"],
            "debris_area": result["debris_area"],
            "retained_pct": result["retained_pct"],
            "runtime": runtime
        }

        print(f"Connected components: {result['component_count']:,}")
        print(f"Original triangles: {len(mesh.triangles):,}")
        print(f"Retained triangles: {len(result['reef'].triangles):,}")
        print(f"Removed triangles: {len(result['debris'].triangles):,}")
        print(f"Reef surface area: {result['reef_area']:.6f}")
        print(f"Removed surface area: {result['debris_area']:.6f}")
        print(f"Retained surface area: {result['retained_pct']:.2f}%")
        print(f"Runtime: {runtime:.2f}s")

        prefix = OUTPUT / f"C5_{year}_to_2019"

        for name in ["reef", "debris"]:
            if len(result[name].triangles) > 0:
                if not o3d.io.write_triangle_mesh(f"{prefix}_{name}.ply", result[name]):
                    raise RuntimeError(f"Failed to save {name} mesh for {year}")

        with open(f"{prefix}_isolation.json", "w") as file:
            json.dump(metadata, file, indent=4)

        del mesh, result

    print(f"\nResults saved to {OUTPUT}")


if __name__ == "__main__":
    main()