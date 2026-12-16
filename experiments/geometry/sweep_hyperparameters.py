"""Evaluate FPFH hyperparameters using independent reef surface resampling."""

import argparse
import csv
import time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

from reefvision.geometry.io import load_mesh, load_point_cloud, save_point_cloud
from reefvision.geometry.preprocessing import preprocess_mesh
from reefvision.geometry.features import extract_fpfh
from reefvision.geometry.matching import match_features

ROOT = Path(__file__).resolve().parents[2]

VOXELS = (0.02, 0.05, 0.075, 0.1)
NORMAL_K = (5, 10, 20, 30)
FEATURE_K = (50, 100, 150, 200)
TOLERANCES = (0.005, 0.01, 0.02, 0.05)

N_POINTS = 500_000
N_QUERIES = 1000
SOURCE_SEED = 42
TARGET_SEED = 123
QUERY_SEED = 42
DISTANCE_POWER = 2

KEYS = (
    "year", "voxel_size", "normal_k", "feature_k",
    "n_points", "source_seed", "target_seed",
    "n_queries", "query_seed", "method"
)

FIELDS = KEYS + (
    "source_count", "target_count", "actual_queries",
    "mean_error", "median_error", "rmse", "p95_error", "max_error",
    "accuracy_0.005", "accuracy_0.01", "accuracy_0.02", "accuracy_0.05",
    "baseline_rmse", "mean_feature_distance",
    "matching_seconds", "extraction_seconds"
)


def get_cloud(year, voxel, normal_k, seed):
    """Load a cached point cloud or preprocess the original mesh."""
    path = ROOT / f"data/processed/C5/C5_{year}_n{N_POINTS}_v{voxel}_k{normal_k}_s{seed}.npz"

    # reuse existing preprocessed data
    if path.exists():
        return load_point_cloud(path)

    print(f"Preprocessing {year} | voxel={voxel} | normal k={normal_k} | seed={seed}", flush=True)

    # load original mesh
    name = "C5_2022.ply" if year == 2022 else f"C5{year}.ply"
    mesh = load_mesh(ROOT / "data/raw/C5" / name)

    # generate processed point cloud
    data = preprocess_mesh(np.asarray(mesh.vertices), np.asarray(mesh.triangles), np.asarray(mesh.vertex_normals),
                           n_points=N_POINTS, voxel_size=voxel, k=normal_k, seed=seed)

    # save point cloud and metadata
    data.update(n_points=N_POINTS, voxel_size=voxel, k=normal_k, seed=seed)
    save_point_cloud(path, data)

    return data


def metrics(errors):
    """Calculate spatial correspondence error and accuracy metrics."""
    result = {
        "mean_error": np.mean(errors),
        "median_error": np.median(errors),
        "rmse": np.sqrt(np.mean(errors ** 2)),
        "p95_error": np.percentile(errors, 95),
        "max_error": np.max(errors)
    }

    # calculate accuracy at each spatial tolerance
    for tolerance in TOLERANCES:
        result[f"accuracy_{tolerance}"] = 100 * np.mean(errors <= tolerance)

    return result


def configuration_key(row):
    """Generate a unique identifier for an experiment."""
    return tuple(str(row[key]) for key in KEYS)


def load_completed(path):
    """Identify experiments already recorded in the CSV."""
    if not path.exists() or path.stat().st_size == 0:
        return set()

    with path.open(newline="") as f:
        reader = csv.DictReader(f)

        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("Existing CSV has a different schema")

        return {configuration_key(row) for row in reader if all(row.get(field) not in (None, "") for field in FIELDS)}


def make_config(year, voxel, normal_k, feature_k):
    """Construct an experiment configuration."""
    return {
        "year": year,
        "voxel_size": voxel,
        "normal_k": normal_k,
        "feature_k": feature_k,
        "n_points": N_POINTS,
        "source_seed": SOURCE_SEED,
        "target_seed": TARGET_SEED,
        "n_queries": N_QUERIES,
        "query_seed": QUERY_SEED,
        "method": "FPFH inverse-squared"
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years", nargs="+", type=int, choices=(2019, 2020, 2022), default=[2019])
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/experiments/fpfh_hyperparameter_sweep.csv")
    args = parser.parse_args()

    # initialize output and resume information
    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed = load_completed(args.output)

    total = len(args.years) * len(VOXELS) * len(NORMAL_K) * len(FEATURE_K)
    current = 0
    start_sweep = time.perf_counter()

    print(f"Years: {args.years}")
    print(f"Voxel sizes: {VOXELS}")
    print(f"Normal k: {NORMAL_K}")
    print(f"FPFH k: {FEATURE_K}")
    print(f"Distance power: {DISTANCE_POWER}")
    print(f"Total configurations: {total}")
    print(f"Output: {args.output}")

    with args.output.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)

        if f.tell() == 0:
            writer.writeheader()
            f.flush()

        for year in args.years:
            for voxel in VOXELS:
                for normal_k in NORMAL_K:

                    # identify unfinished configurations
                    configs = [make_config(year, voxel, normal_k, k) for k in FEATURE_K]
                    pending = [config for config in configs if configuration_key(config) not in completed]

                    current += len(configs) - len(pending)

                    if not pending:
                        continue

                    # load independently sampled point clouds
                    source = get_cloud(year, voxel, normal_k, SOURCE_SEED)
                    target = get_cloud(year, voxel, normal_k, TARGET_SEED)

                    source_points = source["points"]
                    target_points = target["points"]

                    # select reproducible query points
                    rng = np.random.default_rng(QUERY_SEED)
                    n_queries = min(N_QUERIES, len(source_points))
                    query_indices = rng.choice(len(source_points), n_queries, replace=False)
                    query_points = source_points[query_indices]

                    # calculate spatial nearest-neighbor baseline
                    baseline_errors, _ = cKDTree(target_points).query(query_points, workers=-1)
                    baseline_rmse = np.sqrt(np.mean(baseline_errors ** 2))

                    for config in pending:
                        current += 1
                        k = config["feature_k"]

                        if k >= min(len(source_points), len(target_points)):
                            print(f"Skipping {year}, voxel={voxel}, k={k}: insufficient points")
                            continue

                        print(f"\n[{current}/{total}] Year={year} | voxel={voxel} | normal k={normal_k} | FPFH k={k}", flush=True)
                        print(f"Source points: {len(source_points):,}")
                        print(f"Target points: {len(target_points):,}")

                        # extract inverse-squared FPFH descriptors
                        start = time.perf_counter()

                        source_features = extract_fpfh(source_points, source["normals"], k=k, distance_power=DISTANCE_POWER)
                        target_features = extract_fpfh(target_points, target["normals"], k=k, distance_power=DISTANCE_POWER)

                        extraction_seconds = time.perf_counter() - start

                        # match descriptors in feature space
                        start = time.perf_counter()

                        distances, indices = match_features(source_features[query_indices], target_features, k=1)

                        matching_seconds = time.perf_counter() - start

                        # evaluate correspondences in spatial coordinates
                        matched_points = target_points[indices[:, 0]]
                        errors = np.linalg.norm(query_points - matched_points, axis=1)

                        row = dict(
                            config,
                            source_count=len(source_points),
                            target_count=len(target_points),
                            actual_queries=n_queries,
                            baseline_rmse=baseline_rmse,
                            mean_feature_distance=np.mean(distances[:, 0]),
                            matching_seconds=matching_seconds,
                            extraction_seconds=extraction_seconds,
                            **metrics(errors)
                        )

                        # save results immediately
                        writer.writerow(row)
                        f.flush()
                        completed.add(configuration_key(row))

                        # report experiment results
                        print(f"Accuracy within 0.005: {row['accuracy_0.005']:.2f}%")
                        print(f"Accuracy within 0.01:  {row['accuracy_0.01']:.2f}%")
                        print(f"Accuracy within 0.02:  {row['accuracy_0.02']:.2f}%")
                        print(f"Accuracy within 0.05:  {row['accuracy_0.05']:.2f}%")
                        print(f"RMSE: {row['rmse']:.6f}")
                        print(f"Baseline RMSE: {baseline_rmse:.6f}")
                        print(f"Extraction time: {extraction_seconds:.2f}s")
                        print(f"Matching time: {matching_seconds:.2f}s")
                        print(f"Elapsed sweep time: {(time.perf_counter() - start_sweep) / 60:.2f} min", flush=True)

                        # release descriptor arrays
                        del source_features, target_features

                    # release point clouds
                    del source, target, source_points, target_points

    print(f"\nTotal runtime: {(time.perf_counter() - start_sweep) / 60:.2f} min")
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()