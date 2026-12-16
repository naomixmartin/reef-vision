import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from reefvision.geometry.io import load_mesh
from reefvision.geometry.preprocessing import preprocess_mesh, sample_surface
from reefvision.geometry.features import extract_fpfh
from reefvision.geometry.matching import match_features
from reefvision.geometry.registration import transform_points
from reefvision.geometry.ransac import ransac_registration
from reefvision.geometry.remove_structure import remove_geometry, select_removal_centers

from experiments.geometry.evaluate_registration import ablation_load_original_frame_mesh, save_results


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs/experiments/structure_removal"

MESH_PATHS = {
    2019: ROOT / "data/raw/C5/C52019.ply",
    2020: ROOT / "data/raw/C5/C52020.ply",
    2022: ROOT / "data/raw/C5/C5_2022.ply"
}

N_POINTS = 500_000
VOXEL_SIZE = 0.05
NORMAL_K = 30
FEATURE_K = 200
DISTANCE_POWER = 2.0
THRESHOLD = 0.05
CONFIDENCE = 0.999
MAX_ITERATIONS = 100_000
EDGE_RATIO = 0.9

TARGET_SEED = 42
SOURCE_SEED = 123
RANSAC_SEED = 42

FRACTIONS = [0, 0.05, 0.10, 0.20, 0.30, 0.50]
REMOVAL_SEEDS = [42, 123, 456]
MIN_SEPARATION_RATIO = 0.25

R_FORWARD = Rotation.from_euler("xyz", [15, 20, 30], degrees=True).as_matrix()
T_FORWARD = np.array([0.5, -0.3, 0.2])

R_TRUE = R_FORWARD.T
T_TRUE = -R_TRUE @ T_FORWARD


def evaluate_removal(vertices, triangles, normals, target, target_features, year, fraction, centers, removal_seed):
    """Evaluate registration accuracy after localized geometry removal."""
    start = perf_counter()

    # remove geometry around the selected centers
    damaged = remove_geometry(vertices, triangles, normals, fraction, center=centers)

    # verify surface area conservation
    assert np.isclose(damaged["removed_area"] + damaged["retained_area"], damaged["original_area"])
    assert np.isclose(damaged["region_areas"].sum(), damaged["removed_area"])

    # apply a known rigid transformation
    source_vertices = transform_points(damaged["vertices"], R_FORWARD, T_FORWARD)
    source_normals = damaged["vertex_normals"] @ R_FORWARD.T

    # independently preprocess the damaged mesh
    source = preprocess_mesh(source_vertices, damaged["triangles"], source_normals, N_POINTS, VOXEL_SIZE, NORMAL_K, SOURCE_SEED)
    preprocessing_time = perf_counter() - start

    # extract source descriptors
    start = perf_counter()
    source_features = extract_fpfh(source["points"], source["normals"], k=FEATURE_K, distance_power=DISTANCE_POWER)
    extraction_time = perf_counter() - start

    # establish feature correspondences
    start = perf_counter()
    distances, indices = match_features(source_features, target_features)
    matched_target = target["points"][indices[:, 0]]
    matching_time = perf_counter() - start

    # sample retained geometry for exact transformation evaluation
    evaluation_points = sample_surface(damaged["vertices"], damaged["triangles"], 100_000, seed=42)
    evaluation_source = transform_points(evaluation_points, R_FORWARD, T_FORWARD)

    row = {
        "reef": "C5",
        "year": year,
        "removal_seed": removal_seed,
        "n_regions": len(centers),
        "target_fraction": fraction,
        "actual_fraction": damaged["actual_fraction"],
        "original_area": damaged["original_area"],
        "removed_area": damaged["removed_area"],
        "retained_area": damaged["retained_area"],
        "removal_radius": damaged["radius"],
        "center_x": centers[0, 0],
        "center_y": centers[0, 1],
        "center_z": centers[0, 2],
        "removal_centers": json.dumps(centers.tolist()),
        "region_fractions": json.dumps(damaged["region_fractions"].tolist()),
        "min_separation_ratio": MIN_SEPARATION_RATIO,
        "source_points": len(source["points"]),
        "target_points": len(target["points"]),
        "n_points": N_POINTS,
        "voxel_size": VOXEL_SIZE,
        "normal_k": NORMAL_K,
        "feature_k": FEATURE_K,
        "distance_power": DISTANCE_POWER,
        "threshold": THRESHOLD,
        "preprocessing_time": preprocessing_time,
        "extraction_time": extraction_time,
        "matching_time": matching_time
    }

    # estimate the rigid transformation
    start = perf_counter()

    try:
        result = ransac_registration(source["points"], matched_target, threshold=THRESHOLD, max_iterations=MAX_ITERATIONS, confidence=CONFIDENCE, edge_ratio=EDGE_RATIO, seed=RANSAC_SEED)
    except RuntimeError as error:
        row.update({
            "success": False,
            "inlier_count": 0,
            "inlier_ratio": 0,
            "inlier_rmse": np.nan,
            "iterations": np.nan,
            "valid_samples": np.nan,
            "ransac_time": perf_counter() - start,
            "rotation_error": np.nan,
            "translation_error": np.nan,
            "point_rmse": np.nan,
            "point_p95": np.nan,
            "point_max": np.nan
        })

        print(f"Registration failed: {error}")
        return row

    ransac_time = perf_counter() - start

    # evaluate recovery against the exact original coordinates
    recovered = transform_points(evaluation_source, result["R"], result["t"])
    errors = np.linalg.norm(recovered - evaluation_points, axis=1)

    rotation_error = np.degrees(Rotation.from_matrix(result["R"] @ R_TRUE.T).magnitude())
    translation_error = np.linalg.norm(result["t"] - T_TRUE)

    row.update({
        "success": True,
        "inlier_count": result["inlier_count"],
        "inlier_ratio": result["inlier_ratio"],
        "inlier_rmse": result["rmse"],
        "iterations": result["iterations"],
        "valid_samples": result["valid_samples"],
        "ransac_time": ransac_time,
        "rotation_error": rotation_error,
        "translation_error": translation_error,
        "point_rmse": np.sqrt(np.mean(errors ** 2)),
        "point_p95": np.percentile(errors, 95),
        "point_max": errors.max()
    })

    return row


def print_results(row):
    """Print registration recovery metrics."""
    region_fractions = np.asarray(json.loads(row["region_fractions"])) * 100

    print("\n" + "=" * 60)
    print(f"Year: {row['year']}")
    print(f"Removal seed: {row['removal_seed']}")
    print(f"Number of removal centers: {row['n_regions']}")
    print(f"Target removal: {row['target_fraction'] * 100:.2f}%")
    print(f"Actual removal: {row['actual_fraction'] * 100:.4f}%")
    print(f"Removal by region (%): {np.round(region_fractions, 4)}")
    print(f"Removal radius: {row['removal_radius']:.6f}")
    print(f"Source points: {row['source_points']:,}")
    print(f"Target points: {row['target_points']:,}")
    print(f"Registration returned transformation: {row['success']}")
    print(f"Inlier ratio: {row['inlier_ratio'] * 100:.2f}%")
    print(f"Inlier RMSE: {row['inlier_rmse']:.6f}")
    print(f"Rotation error: {row['rotation_error']:.6f} degrees")
    print(f"Translation error: {row['translation_error']:.6f}")
    print(f"Point recovery RMSE: {row['point_rmse']:.6f}")
    print(f"Point recovery P95: {row['point_p95']:.6f}")
    print(f"Maximum point error: {row['point_max']:.6f}")
    print(f"Preprocessing time: {row['preprocessing_time']:.4f}s")
    print(f"Feature extraction time: {row['extraction_time']:.4f}s")
    print(f"Matching time: {row['matching_time']:.4f}s")
    print(f"RANSAC time: {row['ransac_time']:.4f}s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", type=int, nargs="+", choices=[2019, 2020, 2022], default=[2019, 2020, 2022])
    parser.add_argument("--fractions", type=float, nargs="+", default=FRACTIONS)
    parser.add_argument("--seeds", type=int, nargs="+", default=REMOVAL_SEEDS)
    parser.add_argument("--n-regions", type=int, default=3)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.n_regions < 1:
        parser.error("--n-regions must be positive")

    if any(not 0 <= fraction < 1 for fraction in args.fractions):
        parser.error("Removal fractions must be in [0, 1)")

    if args.output is None:
        args.output = OUTPUT / f"structure_removal_{args.n_regions}_regions.csv"

    args.output.parent.mkdir(parents=True, exist_ok=True)

    # prevent accidentally appending duplicate experiments
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")

    for year in args.years:
        print(f"\nPreparing reference mesh: C5 {year}")

        mesh = ablation_load_original_frame_mesh(year, "isolated")

        if not mesh.has_vertex_normals():
            mesh.compute_vertex_normals()

        vertices = np.asarray(mesh.vertices)
        triangles = np.asarray(mesh.triangles)
        normals = np.asarray(mesh.vertex_normals)

        # preprocess the unchanged reference mesh once per year
        target = preprocess_mesh(vertices, triangles, normals, N_POINTS, VOXEL_SIZE, NORMAL_K, TARGET_SEED)
        target_features = extract_fpfh(target["points"], target["normals"], k=FEATURE_K, distance_power=DISTANCE_POWER)

        for removal_seed in args.seeds:
            centers = select_removal_centers(vertices, triangles, args.n_regions, removal_seed, MIN_SEPARATION_RATIO)

            print(f"\nRemoval centers for seed {removal_seed}:")
            print(centers)

            for fraction in sorted(args.fractions):

                # skip redundant zero-removal controls
                if fraction == 0 and removal_seed != args.seeds[0]:
                    continue

                row = evaluate_removal(vertices, triangles, normals, target, target_features, year, fraction, centers, removal_seed)
                print_results(row)
                save_results(args.output, row)

    print(f"\nResults saved to {args.output}")

    # generate figures from the completed evaluation
    from experiments.geometry.plot_structure_removal import main as plot_results

    plot_results(["--input", str(args.output), "--output", str(args.output.parent / (args.output.stem + "_plots")), "--no-show"])


if __name__ == "__main__":
    main()