import argparse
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
from reefvision.geometry.icp import icp_registration
from reefvision.geometry.remove_structure import remove_geometry, select_removal_centers
from experiments.geometry.evaluate_registration import ablation_load_original_frame_mesh, evaluate_alignment, save_results


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs/experiments/icp/icp_evaluation.csv"

MESH_PATHS = {
    2019: ROOT / "data/raw/C5/C52019.ply",
    2020: ROOT / "data/raw/C5/C52020.ply",
    2022: ROOT / "data/raw/C5/C5_2022.ply"
}

YEARS = [2019, 2020, 2022]
PAIRS = [(2019, 2020), (2019, 2022), (2020, 2022)]

# preprocessing parameters
N_POINTS = 500_000
COARSE_VOXEL = 0.05
COARSE_NORMAL_K = 30
FINE_VOXEL = 0.005
FINE_NORMAL_K = 10
FEATURE_K = 200
DISTANCE_POWER = 2.0

# ransac parameters
RANSAC_THRESHOLD = 0.05
RANSAC_SEED = 42
CONFIDENCE = 0.999
MAX_RANSAC_ITERATIONS = 100_000
EDGE_RATIO = 0.9

# icp parameters
ICP_DISTANCE = 0.03
ICP_NORMAL_ANGLE = 45
ICP_ITERATIONS = 50
ROTATION_TOLERANCE = 1e-6
TRANSLATION_TOLERANCE = 1e-6

# synthetic experiment parameters
TARGET_SEED = 42
SOURCE_SEED = 123
REMOVAL_SEED = 123
N_REGIONS = 3
REMOVAL_FRACTIONS = [0.30, 0.50]

R_FORWARD = Rotation.from_euler("xyz", [15, 20, 30], degrees=True).as_matrix()
T_FORWARD = np.array([0.5, -0.3, 0.2])
R_TRUE = R_FORWARD.T
T_TRUE = -R_TRUE @ T_FORWARD

TARGET_CACHE = {}


def get_geometry(year):
    """Load mesh geometry for a survey year."""
    mesh = ablation_load_original_frame_mesh(year, "isolated")

    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()

    return np.asarray(mesh.vertices).copy(), np.asarray(mesh.triangles).copy(), np.asarray(mesh.vertex_normals).copy()


def prepare_clouds(vertices, triangles, normals, seed):
    """Prepare coarse and fine point clouds for registration."""
    coarse = preprocess_mesh(vertices, triangles, normals, N_POINTS, COARSE_VOXEL, COARSE_NORMAL_K, seed)
    fine = preprocess_mesh(vertices, triangles, normals, N_POINTS, FINE_VOXEL, FINE_NORMAL_K, seed)

    features = extract_fpfh(coarse["points"], coarse["normals"], k=FEATURE_K, distance_power=DISTANCE_POWER)

    return {"coarse": coarse, "fine": fine, "features": features}


def get_target(year):
    """Prepare and cache the target registration data."""
    if year not in TARGET_CACHE:
        vertices, triangles, normals = get_geometry(year)
        TARGET_CACHE[year] = prepare_clouds(vertices, triangles, normals, TARGET_SEED)

    return TARGET_CACHE[year]


def evaluate_recovery(points, R, t):
    """Evaluate transformation recovery against exact ground truth."""
    recovered = transform_points(points, R, t)
    expected = transform_points(points, R_TRUE, T_TRUE)

    errors = np.linalg.norm(recovered - expected, axis=1)

    return {
        "rotation_error": np.rad2deg(Rotation.from_matrix(R @ R_TRUE.T).magnitude()),
        "translation_error": np.linalg.norm(t - T_TRUE),
        "point_rmse": np.sqrt(np.mean(errors ** 2)),
        "point_p95": np.percentile(errors, 95),
        "point_max": np.max(errors)
    }


def add_metrics(row, metrics, prefix):
    """Add prefixed evaluation metrics to a result row."""
    for key, value in metrics.items():
        row[f"{prefix}_{key}"] = value


def run_registration(source, target):
    """Perform coarse RANSAC followed by robust point-to-plane ICP."""
    source_coarse = source["coarse"]
    target_coarse = target["coarse"]

    source_fine = source["fine"]
    target_fine = target["fine"]

    # match coarse fpfh descriptors
    _, indices = match_features(source["features"], target["features"])
    matched_target = target_coarse["points"][indices[:, 0]]

    # estimate the initial transformation
    start = perf_counter()

    ransac = ransac_registration(source_coarse["points"], matched_target, threshold=RANSAC_THRESHOLD, max_iterations=MAX_RANSAC_ITERATIONS, confidence=CONFIDENCE, edge_ratio=EDGE_RATIO, seed=RANSAC_SEED)

    ransac_time = perf_counter() - start

    # refine the transformation using fine point clouds
    start = perf_counter()

    icp = icp_registration(
        source_fine["points"], target_fine["points"],
        R_init=ransac["R"], t_init=ransac["t"],
        source_normals=source_fine["normals"],
        target_normals=target_fine["normals"],
        method="point_to_plane",
        max_distance=ICP_DISTANCE,
        max_normal_angle=ICP_NORMAL_ANGLE,
        max_iterations=ICP_ITERATIONS,
        rotation_tolerance=ROTATION_TOLERANCE,
        translation_tolerance=TRANSLATION_TOLERANCE
    )

    icp_time = perf_counter() - start

    return ransac, icp, ransac_time, icp_time


def evaluate_case(source, target, experiment, reference_year, moving_year, fraction=0.0, evaluation_points=None):
    """Compare registration accuracy before and after ICP."""
    ransac, icp, ransac_time, icp_time = run_registration(source, target)

    source_points = source["fine"]["points"]
    target_points = target["fine"]["points"]

    # evaluate spatial alignment using identical point clouds
    ransac_points = transform_points(source_points, ransac["R"], ransac["t"])
    icp_points = transform_points(source_points, icp["R"], icp["t"])

    ransac_alignment = evaluate_alignment(ransac_points, target_points, threshold=0.05)
    icp_alignment = evaluate_alignment(icp_points, target_points, threshold=0.05)

    row = {
        "reef": "C5",
        "experiment": experiment,
        "reference_year": reference_year,
        "moving_year": moving_year,
        "removal_fraction": fraction,
        "source_points": len(source_points),
        "target_points": len(target_points),
        "ransac_inlier_ratio": ransac["inlier_ratio"],
        "ransac_iterations": ransac["iterations"],
        "ransac_time": ransac_time,
        "icp_time": icp_time,
        "icp_iterations": icp["iterations"],
        "icp_converged": icp["converged"],
        "icp_fitness": icp["fitness"],
        "icp_correspondence_rmse": icp["rmse"],
        "icp_max_distance": ICP_DISTANCE,
        "icp_max_normal_angle": ICP_NORMAL_ANGLE
    }

    add_metrics(row, ransac_alignment, "ransac_alignment")
    add_metrics(row, icp_alignment, "icp_alignment")

    # evaluate exact transformation recovery when ground truth exists
    if evaluation_points is not None:
        ransac_recovery = evaluate_recovery(evaluation_points, ransac["R"], ransac["t"])
        icp_recovery = evaluate_recovery(evaluation_points, icp["R"], icp["t"])
    else:
        keys = ["rotation_error", "translation_error", "point_rmse", "point_p95", "point_max"]
        ransac_recovery = dict.fromkeys(keys, np.nan)
        icp_recovery = dict.fromkeys(keys, np.nan)

    add_metrics(row, ransac_recovery, "ransac")
    add_metrics(row, icp_recovery, "icp")

    # calculate percentage improvement
    baseline = ransac_alignment["rmse"]
    row["alignment_improvement"] = 100 * (1 - icp_alignment["rmse"] / baseline) if baseline > 0 else np.nan

    baseline = ransac_recovery["point_rmse"]
    row["recovery_improvement"] = 100 * (1 - icp_recovery["point_rmse"] / baseline) if baseline > 0 else np.nan

    return row


def run_synthetic(year, fraction):
    """Evaluate registration under known transformations and structural removal."""
    vertices, triangles, normals = get_geometry(year)
    target = get_target(year)

    if fraction > 0:
        centers = select_removal_centers(vertices, triangles, N_REGIONS, REMOVAL_SEED, 0.25)
        damaged = remove_geometry(vertices, triangles, normals, fraction, center=centers)

        vertices = damaged["vertices"]
        triangles = damaged["triangles"]
        normals = damaged["vertex_normals"]

    # apply the known transformation to the source geometry
    source_vertices = transform_points(vertices, R_FORWARD, T_FORWARD)
    source_normals = normals @ R_FORWARD.T

    source = prepare_clouds(source_vertices, triangles, source_normals, SOURCE_SEED)

    # independently sample retained geometry for exact recovery evaluation
    evaluation_points = sample_surface(vertices, triangles, 100_000, TARGET_SEED)
    evaluation_points = transform_points(evaluation_points, R_FORWARD, T_FORWARD)

    experiment = "recovery" if fraction == 0 else "removal"

    return evaluate_case(source, target, experiment, year, year, fraction, evaluation_points)


def run_temporal(reference_year, moving_year):
    """Evaluate registration between different survey years."""
    target = get_target(reference_year)
    source = get_target(moving_year)

    return evaluate_case(source, target, "temporal", reference_year, moving_year)


def print_results(row):
    """Print the registration comparison for one experiment."""
    print(f"\nExperiment: {row['experiment']}")
    print(f"Reference year: {row['reference_year']}")
    print(f"Moving year: {row['moving_year']}")
    print(f"Removal: {row['removal_fraction'] * 100:.0f}%")

    print("\nAlignment RMSE:")
    print(f"  RANSAC: {row['ransac_alignment_rmse']:.6f}")
    print(f"  ICP:    {row['icp_alignment_rmse']:.6f}")
    print(f"  Improvement: {row['alignment_improvement']:.2f}%")

    if row["experiment"] != "temporal":
        print("\nPoint recovery RMSE:")
        print(f"  RANSAC: {row['ransac_point_rmse']:.6f}")
        print(f"  ICP:    {row['icp_point_rmse']:.6f}")
        print(f"  Improvement: {row['recovery_improvement']:.2f}%")

        print("\nRotation error:")
        print(f"  RANSAC: {row['ransac_rotation_error']:.6f} degrees")
        print(f"  ICP:    {row['icp_rotation_error']:.6f} degrees")

        print("\nTranslation error:")
        print(f"  RANSAC: {row['ransac_translation_error']:.6f}")
        print(f"  ICP:    {row['icp_translation_error']:.6f}")

    print(f"\nICP fitness: {row['icp_fitness'] * 100:.2f}%")
    print(f"ICP converged: {row['icp_converged']}")
    print(f"ICP iterations: {row['icp_iterations']}")
    print(f"RANSAC time: {row['ransac_time']:.4f}s")
    print(f"ICP time: {row['icp_time']:.4f}s")
    print("-" * 60, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=["recovery", "removal", "temporal", "all"], default="all")
    parser.add_argument("--years", nargs="+", type=int, choices=YEARS, default=YEARS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")

    if args.experiment in ("recovery", "all"):
        for year in args.years:
            row = run_synthetic(year, 0.0)
            save_results(args.output, row)
            print_results(row)

    if args.experiment in ("removal", "all"):
        for year in args.years:
            for fraction in REMOVAL_FRACTIONS:
                row = run_synthetic(year, fraction)
                save_results(args.output, row)
                print_results(row)

    if args.experiment in ("temporal", "all"):
        for reference_year, moving_year in PAIRS:
            row = run_temporal(reference_year, moving_year)
            save_results(args.output, row)
            print_results(row)

    print(f"\nResults saved to {args.output}")

    # generate figures from the completed evaluation
    from experiments.geometry.plot_icp import main as plot_results

    plot_results(["--input", str(args.output), "--output", str(args.output.parent / (args.output.stem + "_plots")), "--no-show"])


if __name__ == "__main__":
    main()