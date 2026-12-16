import argparse
import csv
import time
from time import perf_counter
import pandas as pd
from reefvision.geometry.preprocessing import sample_surface
from reefvision.geometry.registration_pipeline import prepare_mesh, register_clouds
from pathlib import Path
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from reefvision.geometry.io import load_mesh, load_point_cloud
from reefvision.geometry.preprocessing import preprocess_mesh
from reefvision.geometry.features import extract_fpfh
from reefvision.geometry.matching import match_features
from reefvision.geometry.registration import transform_points
from reefvision.geometry.ransac import ransac_registration, evaluate_transform


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs/experiments/registration"

YEARS = [2019, 2020, 2022]
PAIRS = [(2019, 2020), (2019, 2022), (2020, 2022)]

MESH_PATHS = {
    2019: ROOT / "data/raw/C5/C52019.ply",
    2020: ROOT / "data/raw/C5/C52020.ply",
    2022: ROOT / "data/raw/C5/C5_2022.ply"
}

N_POINTS = 500_000
DISTANCE_POWER = 2.0
CONFIDENCE = 0.999
EDGE_RATIO = 0.9
MAX_ITERATIONS = 100_000
SEED = 42

RECOVERY_TRANSFORMS = {
    "small": ([5, 5, 5], [0.05, 0.05, 0.05]),
    "moderate": ([15, 20, 30], [0.5, -0.3, 0.2]),
    "large": ([45, 60, 90], [2.0, -3.0, 5.0])
}

CLOUD_CACHE = {}
FEATURE_CACHE = {}
MATCH_CACHE = {}
RESULT_CACHE = {}


def load_cloud(year: int, voxel_size: float, normal_k: int) -> dict:
    """Load and cache a preprocessed point cloud."""

    key = (year, voxel_size, normal_k)

    if key not in CLOUD_CACHE:
        mesh = ablation_load_original_frame_mesh(year, "isolated")
        CLOUD_CACHE[key] = preprocess_mesh(np.asarray(mesh.vertices), np.asarray(mesh.triangles), np.asarray(mesh.vertex_normals), N_POINTS, voxel_size, normal_k, SEED)

    return CLOUD_CACHE[key]


def load_features(year: int, args) -> tuple[np.ndarray, float]:
    """Extract and cache FPFH descriptors."""

    key = (year, args.voxel_size, args.normal_k, args.feature_k)

    if key not in FEATURE_CACHE:
        cloud = load_cloud(year, args.voxel_size, args.normal_k)

        start = time.perf_counter()
        features = extract_fpfh(cloud["points"], cloud["normals"], k=args.feature_k, distance_power=DISTANCE_POWER)
        elapsed = time.perf_counter() - start

        FEATURE_CACHE[key] = (features, elapsed)

    return FEATURE_CACHE[key]


def prepare_pair(reference: int, moving: int, args) -> dict:
    """Prepare point clouds and candidate feature correspondences."""

    key = (reference, moving, args.voxel_size, args.normal_k, args.feature_k)

    if key in MATCH_CACHE:
        return MATCH_CACHE[key]

    source = load_cloud(moving, args.voxel_size, args.normal_k)
    target = load_cloud(reference, args.voxel_size, args.normal_k)

    source_features, source_time = load_features(moving, args)
    target_features, target_time = load_features(reference, args)

    start = time.perf_counter()
    distances, indices = match_features(source_features, target_features)
    matching_time = time.perf_counter() - start

    source_points = source["points"]
    target_points = target["points"]

    pair = {
        "source": source_points,
        "target": target_points,
        "matched_target": target_points[indices[:, 0]],
        "indices": indices[:, 0],
        "distances": distances,
        "source_fine": load_cloud(moving, 0.005, 10)["points"],
        "target_fine": load_cloud(reference, 0.005, 10)["points"],
        "extraction_time": source_time + target_time,
        "matching_time": matching_time
    }

    MATCH_CACHE[key] = pair

    return pair


def evaluate_alignment(source: np.ndarray, target: np.ndarray, threshold: float = 0.05) -> dict:
    """Evaluate symmetric nearest-neighbor alignment."""

    forward, _ = cKDTree(target).query(source, workers=-1)
    reverse, _ = cKDTree(source).query(target, workers=-1)
    distances = np.concatenate((forward, reverse))

    return {
        "mean": np.mean(distances),
        "median": np.median(distances),
        "rmse": np.sqrt(np.mean(distances ** 2)),
        "p95": np.percentile(distances, 95),
        "max": np.max(distances),
        "overlap": np.mean(distances <= threshold)
    }


def print_alignment(name: str, metrics: dict, threshold: float):
    """Print alignment metrics."""

    print(f"\n{name}")
    print(f"Mean distance: {metrics['mean']:.6f}")
    print(f"Median distance: {metrics['median']:.6f}")
    print(f"RMSE: {metrics['rmse']:.6f}")
    print(f"P95 distance: {metrics['p95']:.6f}")
    print(f"Maximum distance: {metrics['max']:.6f}")
    print(f"Overlap within {threshold}: {metrics['overlap']:.2%}")


def percentage_improvement(before: float, after: float) -> float:
    """Calculate percentage reduction in an error metric."""

    return 100 * (before - after) / before if before > 1e-12 else np.nan


def save_results(path: Path, row: dict):
    """Append experiment results to a CSV file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0

    if exists:
        with path.open("r", newline="") as file:
            reader = csv.reader(file)

            if next(reader) != list(row.keys()):
                raise ValueError(f"CSV schema mismatch: {path}")

    with path.open("a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row.keys()))

        if not exists:
            writer.writeheader()

        writer.writerow(row)

    print(f"\nResults saved to: {path}")


def add_transform(row: dict, R: np.ndarray, t: np.ndarray, prefix: str = ""):
    """Add rotation and translation components to a result row."""

    for i in range(3):
        for j in range(3):
            row[f"{prefix}R{i}{j}"] = R[i, j]

    for i, axis in enumerate(["x", "y", "z"]):
        row[f"{prefix}t_{axis}"] = t[i]


def make_transform(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Construct a homogeneous rigid transformation matrix."""

    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t

    return T


def transform_error(R_est: np.ndarray, t_est: np.ndarray, R_true: np.ndarray, t_true: np.ndarray, points: np.ndarray) -> dict:
    """Measure differences between two rigid transformations."""

    rotation_error = np.degrees(Rotation.from_matrix(R_est @ R_true.T).magnitude())
    translation_error = np.linalg.norm(t_est - t_true)

    estimated = transform_points(points, R_est, t_est)
    expected = transform_points(points, R_true, t_true)

    errors = np.linalg.norm(estimated - expected, axis=1)

    return {
        "rotation_error_degrees": rotation_error,
        "translation_error": translation_error,
        "point_rmse": np.sqrt(np.mean(errors ** 2)),
        "point_p95": np.percentile(errors, 95),
        "point_max": np.max(errors)
    }


def experiment_parameters(args) -> dict:
    """Return shared registration experiment parameters."""

    return {
        "reef": "C5",
        "n_points": N_POINTS,
        "voxel_size": args.voxel_size,
        "normal_k": args.normal_k,
        "feature_k": args.feature_k,
        "distance_power": DISTANCE_POWER,
        "ransac_threshold": args.threshold,
        "evaluation_threshold": args.evaluation_threshold,
        "confidence": CONFIDENCE,
        "edge_ratio": EDGE_RATIO,
        "max_iterations": MAX_ITERATIONS
    }


def make_cloud(points: np.ndarray) -> o3d.geometry.PointCloud:
    """Convert a NumPy array into an Open3D point cloud."""

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)

    return cloud


def visualize_alignment(source: np.ndarray, target: np.ndarray, title: str):
    """Visualize overlapping source and target point clouds."""

    source_cloud = make_cloud(source)
    target_cloud = make_cloud(target)

    source_cloud.paint_uniform_color([0.9, 0.3, 0.2])
    target_cloud.paint_uniform_color([0.2, 0.5, 0.9])

    o3d.visualization.draw_geometries([source_cloud, target_cloud], window_name=title, width=1200, height=800)


def run_custom_ransac(source: np.ndarray, matched_target: np.ndarray, args, seed: int = SEED) -> tuple[dict, float]:
    """Run custom RANSAC and measure its runtime."""

    start = time.perf_counter()
    result = ransac_registration(source, matched_target, threshold=args.threshold, max_iterations=MAX_ITERATIONS, confidence=CONFIDENCE, edge_ratio=EDGE_RATIO, seed=seed)

    return result, time.perf_counter() - start


def get_registration(reference: int, moving: int, args) -> tuple[dict, float]:
    """Retrieve or calculate a temporal registration result."""

    key = (reference, moving, args.voxel_size, args.normal_k, args.feature_k, args.threshold)

    if key not in RESULT_CACHE:
        pair = prepare_pair(reference, moving, args)
        RESULT_CACHE[key] = run_custom_ransac(pair["source"], pair["matched_target"], args)

    return RESULT_CACHE[key]


def run_temporal(reference: int, moving: int, args):
    """Evaluate temporal registration using custom FPFH and RANSAC."""

    print(f"\n{'=' * 60}")
    print(f"TEMPORAL REGISTRATION: {moving} -> {reference}")

    pair = prepare_pair(reference, moving, args)
    result, ransac_time = get_registration(reference, moving, args)

    R, t = result["R"], result["t"]

    source_fine = pair["source_fine"]
    target_fine = pair["target_fine"]
    aligned = transform_points(source_fine, R, t)

    before = evaluate_alignment(source_fine, target_fine, args.evaluation_threshold)
    after = evaluate_alignment(aligned, target_fine, args.evaluation_threshold)

    extraction_time = pair["extraction_time"]
    matching_time = pair["matching_time"]
    total_time = extraction_time + matching_time + ransac_time

    rotation_magnitude = np.degrees(Rotation.from_matrix(R).magnitude())
    translation_magnitude = np.linalg.norm(t)

    print(f"Reference year: {reference}")
    print(f"Moving year: {moving}")
    print(f"Source points: {len(pair['source']):,}")
    print(f"Target points: {len(pair['target']):,}")
    print(f"Feature extraction time: {extraction_time:.4f} seconds")
    print(f"Feature matching time: {matching_time:.4f} seconds")
    print(f"Candidate correspondences: {len(pair['indices']):,}")
    print(f"Mean descriptor distance: {pair['distances'].mean():.6f}")
    print(f"RANSAC time: {ransac_time:.4f} seconds")
    print(f"Iterations: {result['iterations']:,}")
    print(f"Valid samples: {result['valid_samples']:,}")
    print(f"Inliers: {result['inlier_count']:,}")
    print(f"Inlier ratio: {result['inlier_ratio']:.2%}")
    print(f"Inlier RMSE: {result['rmse']:.6f}")

    print("\nEstimated rotation:")
    print(R)
    print(f"\nEstimated translation: {t}")
    print(f"Rotation magnitude: {rotation_magnitude:.6f} degrees")
    print(f"Translation magnitude: {translation_magnitude:.6f}")

    print_alignment("Before registration", before, args.evaluation_threshold)
    print_alignment("After registration", after, args.evaluation_threshold)

    improvements = {}

    for metric in ["mean", "median", "rmse", "p95", "max"]:
        improvements[metric] = percentage_improvement(before[metric], after[metric])

    overlap_improvement = 100 * (after["overlap"] - before["overlap"])

    print(f"\nRMSE improvement: {improvements['rmse']:.2f}%")
    print(f"Overlap improvement: {overlap_improvement:.2f} percentage points")
    print(f"Total registration time: {total_time:.4f} seconds")

    # preserve the original temporal csv schema
    row = {
        "reef": "C5",
        "method": "FPFH + RANSAC",
        "reference_year": reference,
        "moving_year": moving,
        "n_points": N_POINTS,
        "voxel_size": args.voxel_size,
        "normal_k": args.normal_k,
        "feature_k": args.feature_k,
        "distance_power": DISTANCE_POWER,
        "ransac_threshold": args.threshold,
        "evaluation_threshold": args.evaluation_threshold,
        "evaluation_voxel_size": 0.005,
        "evaluation_normal_k": 10,
        "confidence": CONFIDENCE,
        "edge_ratio": EDGE_RATIO,
        "max_iterations": MAX_ITERATIONS,
        "seed": SEED,
        "source_count": len(pair["source"]),
        "target_count": len(pair["target"]),
        "source_fine_count": len(source_fine),
        "target_fine_count": len(target_fine),
        "candidate_correspondences": len(pair["indices"]),
        "mean_descriptor_distance": pair["distances"].mean(),
        "iterations": result["iterations"],
        "valid_samples": result["valid_samples"],
        "inlier_count": result["inlier_count"],
        "inlier_ratio": result["inlier_ratio"],
        "inlier_rmse": result["rmse"],
        "rotation_degrees": rotation_magnitude,
        "translation_magnitude": translation_magnitude
    }

    add_transform(row, R, t)

    for metric, value in before.items():
        row[f"before_{metric}"] = value

    for metric, value in after.items():
        row[f"after_{metric}"] = value

    for metric, value in improvements.items():
        row[f"{metric}_improvement_pct"] = value

    row["overlap_improvement_pp"] = overlap_improvement
    row["extraction_seconds"] = extraction_time
    row["matching_seconds"] = matching_time
    row["ransac_seconds"] = ransac_time
    row["total_seconds"] = total_time

    save_results(args.output, row)

    if not args.no_show:
        visualize_alignment(source_fine, target_fine, f"{moving} -> {reference}: Before RANSAC")
        visualize_alignment(aligned, target_fine, f"{moving} -> {reference}: After RANSAC")


def read_saved_transform(reference: int, moving: int, args) -> np.ndarray:
    """Read the latest matching transformation from the temporal results CSV."""

    with args.output.open("r", newline="") as file:
        rows = list(csv.DictReader(file))

    expected = {
        "reference_year": reference,
        "moving_year": moving,
        "n_points": N_POINTS,
        "voxel_size": args.voxel_size,
        "normal_k": args.normal_k,
        "feature_k": args.feature_k,
        "distance_power": DISTANCE_POWER,
        "ransac_threshold": args.threshold,
        "confidence": CONFIDENCE,
        "edge_ratio": EDGE_RATIO,
        "max_iterations": MAX_ITERATIONS,
        "seed": SEED
    }

    for row in reversed(rows):
        if row["reef"] != "C5" or row["method"] != "FPFH + RANSAC":
            continue

        if not all(np.isclose(float(row[key]), value) for key, value in expected.items()):
            continue

        R = np.array([[float(row[f"R{i}{j}"]) for j in range(3)] for i in range(3)])
        t = np.array([float(row[f"t_{axis}"]) for axis in ["x", "y", "z"]])

        return make_transform(R, t)

    raise ValueError(f"No matching saved registration for {moving} -> {reference}")


def run_cycle(args):
    """Evaluate consistency between direct and indirect registration paths."""

    print(f"\n{'=' * 60}")
    print("CYCLE CONSISTENCY")

    T_20_19 = read_saved_transform(2019, 2020, args)
    T_22_19 = read_saved_transform(2019, 2022, args)
    T_22_20 = read_saved_transform(2020, 2022, args)

    # compose the indirect registration path
    direct = T_22_19
    indirect = T_20_19 @ T_22_20

    # calculate residual transformation
    residual = np.linalg.inv(direct) @ indirect

    points = load_cloud(2022, 0.005, 10)["points"]

    errors = transform_error(indirect[:3, :3], indirect[:3, 3], direct[:3, :3], direct[:3, 3], points)

    print("\nDirect transformation:")
    print(direct)

    print("\nIndirect transformation:")
    print(indirect)

    print("\nResidual transformation:")
    print(residual)

    print(f"\nCycle rotation error: {errors['rotation_error_degrees']:.6f} degrees")
    print(f"Cycle translation error: {errors['translation_error']:.6f}")
    print(f"Cycle point RMSE: {errors['point_rmse']:.6f}")
    print(f"Cycle point P95: {errors['point_p95']:.6f}")
    print(f"Cycle point maximum: {errors['point_max']:.6f}")

    row = experiment_parameters(args)
    row.update({"reference_year": 2019, "intermediate_year": 2020, "moving_year": 2022})
    row.update(errors)

    add_transform(row, direct[:3, :3], direct[:3, 3], "direct_")
    add_transform(row, indirect[:3, :3], indirect[:3, 3], "indirect_")
    add_transform(row, residual[:3, :3], residual[:3, 3], "residual_")

    save_results(OUTPUT / "registration_cycle_consistency.csv", row)

    if not args.no_show:
        direct_points = transform_points(points, direct[:3, :3], direct[:3, 3])
        indirect_points = transform_points(points, indirect[:3, :3], indirect[:3, 3])

        visualize_alignment(indirect_points, direct_points, "Cycle consistency: Direct vs indirect")


def run_open3d_ransac(pair: dict, args) -> tuple[np.ndarray, np.ndarray, float]:
    """Estimate a transformation using Open3D and shared correspondences."""

    source = make_cloud(pair["source"])
    target = make_cloud(pair["target"])

    correspondences = np.column_stack((np.arange(len(pair["source"])), pair["indices"])).astype(np.int32)
    correspondences = o3d.utility.Vector2iVector(correspondences)

    o3d.utility.random.seed(SEED)

    start = time.perf_counter()

    result = o3d.pipelines.registration.registration_ransac_based_on_correspondence(
        source,
        target,
        correspondences,
        args.threshold,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        3,
        [o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(EDGE_RATIO),
         o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(args.threshold)],
        o3d.pipelines.registration.RANSACConvergenceCriteria(MAX_ITERATIONS, CONFIDENCE)
    )

    elapsed = time.perf_counter() - start

    if len(result.correspondence_set) < 3:
        raise RuntimeError("Open3D RANSAC failed to find sufficient correspondences")

    T = result.transformation

    return T[:3, :3], T[:3, 3], elapsed


def run_benchmark(reference: int, moving: int, args):
    """Compare custom RANSAC against Open3D using shared feature matches."""

    print(f"\n{'=' * 60}")
    print(f"OPEN3D BENCHMARK: {moving} -> {reference}")

    pair = prepare_pair(reference, moving, args)

    custom, custom_time = get_registration(reference, moving, args)
    R_o3d, t_o3d, open3d_time = run_open3d_ransac(pair, args)

    methods = {"Custom RANSAC": (custom["R"], custom["t"], custom_time), "Open3D RANSAC": (R_o3d, t_o3d, open3d_time)}

    before = evaluate_alignment(pair["source_fine"], pair["target_fine"], args.evaluation_threshold)

    for method, (R, t, elapsed) in methods.items():

        # evaluate identical candidate feature correspondences
        inliers, inlier_rmse = evaluate_transform(pair["source"], pair["matched_target"], R, t, args.threshold)

        aligned = transform_points(pair["source_fine"], R, t)
        after = evaluate_alignment(aligned, pair["target_fine"], args.evaluation_threshold)

        improvement = percentage_improvement(before["rmse"], after["rmse"])

        agreement = transform_error(R, t, custom["R"], custom["t"], pair["source_fine"])

        print(f"\n{method}")
        print(f"RANSAC runtime: {elapsed:.6f} seconds")
        print(f"Inlier ratio: {inliers.mean():.2%}")
        print(f"Inlier RMSE: {inlier_rmse:.6f}")
        print(f"Final alignment RMSE: {after['rmse']:.6f}")
        print(f"Final overlap: {after['overlap']:.2%}")
        print(f"RMSE improvement: {improvement:.2f}%")
        print(f"Rotation difference from custom: {agreement['rotation_error_degrees']:.6f} degrees")
        print(f"Point RMSE from custom: {agreement['point_rmse']:.6f}")

        row = experiment_parameters(args)

        row.update({
            "reference_year": reference,
            "moving_year": moving,
            "method": method,
            "seed": SEED,
            "candidate_correspondences": len(inliers),
            "inlier_count": np.count_nonzero(inliers),
            "inlier_ratio": inliers.mean(),
            "inlier_rmse": inlier_rmse,
            "ransac_seconds": elapsed,
            "extraction_seconds": pair["extraction_time"],
            "matching_seconds": pair["matching_time"],
            "total_seconds": elapsed + pair["extraction_time"] + pair["matching_time"],
            "rmse_improvement_pct": improvement
        })

        for metric, value in before.items():
            row[f"before_{metric}"] = value

        for metric, value in after.items():
            row[f"after_{metric}"] = value

        for metric, value in agreement.items():
            row[f"difference_from_custom_{metric}"] = value

        add_transform(row, R, t)
        save_results(OUTPUT / "registration_benchmark.csv", row)

        if not args.no_show:
            visualize_alignment(aligned, pair["target_fine"], f"{method}: {moving} -> {reference}")


def run_stability(reference: int, moving: int, args):
    """Evaluate registration sensitivity to random RANSAC seeds."""

    print(f"\n{'=' * 60}")
    print(f"RANDOM SEED STABILITY: {moving} -> {reference}")

    pair = prepare_pair(reference, moving, args)
    baseline, _ = get_registration(reference, moving, args)

    rows = []

    for seed in range(SEED, SEED + args.n_seeds):

        try:
            result, elapsed = run_custom_ransac(pair["source"], pair["matched_target"], args, seed)

        except RuntimeError as error:
            print(f"Seed {seed}: FAILED ({error})")
            result = None
            elapsed = np.nan

        row = experiment_parameters(args)

        row.update({
            "reference_year": reference,
            "moving_year": moving,
            "seed": seed,
            "success": result is not None,
            "iterations": result["iterations"] if result else np.nan,
            "valid_samples": result["valid_samples"] if result else np.nan,
            "inlier_count": result["inlier_count"] if result else np.nan,
            "inlier_ratio": result["inlier_ratio"] if result else np.nan,
            "inlier_rmse": result["rmse"] if result else np.nan,
            "ransac_seconds": elapsed
        })

        if result is not None:
            R, t = result["R"], result["t"]

            aligned = transform_points(pair["source_fine"], R, t)
            alignment = evaluate_alignment(aligned, pair["target_fine"], args.evaluation_threshold)

            agreement = transform_error(R, t, baseline["R"], baseline["t"], pair["source_fine"])

        else:
            R = np.full((3, 3), np.nan)
            t = np.full(3, np.nan)

            alignment = dict.fromkeys(["mean", "median", "rmse", "p95", "max", "overlap"], np.nan)
            agreement = dict.fromkeys(["rotation_error_degrees", "translation_error", "point_rmse", "point_p95", "point_max"], np.nan)

        for metric, value in alignment.items():
            row[f"after_{metric}"] = value

        for metric, value in agreement.items():
            row[f"difference_from_seed42_{metric}"] = value

        add_transform(row, R, t)

        rows.append(row)

        save_results(OUTPUT / "registration_stability.csv", row)

        if result is not None:
            print(f"Seed {seed}: RMSE={alignment['rmse']:.6f}, overlap={alignment['overlap']:.2%}, rotation difference={agreement['rotation_error_degrees']:.4f} degrees")

    successful = [row for row in rows if row["success"]]

    print(f"\nSuccessful runs: {len(successful)}/{len(rows)}")

    if not successful:
        return

    metrics = [
        "after_rmse",
        "after_overlap",
        "inlier_ratio",
        "ransac_seconds",
        "difference_from_seed42_rotation_error_degrees",
        "difference_from_seed42_translation_error",
        "difference_from_seed42_point_rmse"
    ]

    summary = experiment_parameters(args)

    summary.update({
        "reference_year": reference,
        "moving_year": moving,
        "n_seeds": len(rows),
        "successful_runs": len(successful),
        "success_rate": len(successful) / len(rows)
    })

    print("\nStability summary:")

    for metric in metrics:
        values = np.array([row[metric] for row in successful])

        statistics = {
            "mean": np.mean(values),
            "std": np.std(values),
            "min": np.min(values),
            "max": np.max(values)
        }

        print(f"{metric}: mean={statistics['mean']:.6f}, std={statistics['std']:.6f}, min={statistics['min']:.6f}, max={statistics['max']:.6f}")

        for statistic, value in statistics.items():
            summary[f"{metric}_{statistic}"] = value

    save_results(OUTPUT / "registration_stability_summary.csv", summary)


def run_recovery(year: int, args):
    """Evaluate absolute transformation recovery using real reef geometry."""

    print(f"\n{'=' * 60}")
    print(f"KNOWN TRANSFORMATION RECOVERY: {year}")

    mesh = ablation_load_original_frame_mesh(year, "isolated")

    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    vertex_normals = np.asarray(mesh.vertex_normals)

    # use the original reef as the reference
    target = load_cloud(year, args.voxel_size, args.normal_k)
    target_features, target_extraction_time = load_features(year, args)

    target_fine = load_cloud(year, 0.005, 10)["points"]

    for difficulty, (angles, translation) in RECOVERY_TRANSFORMS.items():

        print(f"\nDifficulty: {difficulty}")

        # define the artificial forward transformation
        R_forward = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
        t_forward = np.asarray(translation, dtype=float)

        # calculate the exact inverse transformation
        R_true = R_forward.T
        t_true = -R_true @ t_forward

        # transform raw geometry before preprocessing
        transformed_vertices = transform_points(vertices, R_forward, t_forward)
        transformed_normals = vertex_normals @ R_forward.T

        # independently sample and preprocess the transformed mesh
        start = time.perf_counter()
        source = preprocess_mesh(transformed_vertices, triangles, transformed_normals, n_points=N_POINTS, voxel_size=args.voxel_size, k=args.normal_k, seed=123)
        preprocessing_time = time.perf_counter() - start

        # extract descriptors from transformed geometry
        start = time.perf_counter()
        source_features = extract_fpfh(source["points"], source["normals"], k=args.feature_k, distance_power=DISTANCE_POWER)
        extraction_time = time.perf_counter() - start + target_extraction_time

        # establish feature correspondences
        start = time.perf_counter()

        distances, indices = match_features(source_features, target_features)
        matched_target = target["points"][indices[:, 0]]

        matching_time = time.perf_counter() - start

        # preserve exact point identities for recovery evaluation
        source_fine = transform_points(target_fine, R_forward, t_forward)

        before = evaluate_alignment(source_fine, target_fine, args.evaluation_threshold)

        try:
            result, ransac_time = run_custom_ransac(source["points"], matched_target, args)

        except RuntimeError as error:
            print(f"Recovery failed: {error}")
            result = None
            ransac_time = np.nan

        if result is not None:
            R_est, t_est = result["R"], result["t"]

            # compare estimated inverse against the exact inverse
            errors = transform_error(R_est, t_est, R_true, t_true, source_fine)

            recovered = transform_points(source_fine, R_est, t_est)
            after = evaluate_alignment(recovered, target_fine, args.evaluation_threshold)

        else:
            R_est = np.full((3, 3), np.nan)
            t_est = np.full(3, np.nan)

            errors = dict.fromkeys(["rotation_error_degrees", "translation_error", "point_rmse", "point_p95", "point_max"], np.nan)
            after = dict.fromkeys(["mean", "median", "rmse", "p95", "max", "overlap"], np.nan)

        row = experiment_parameters(args)

        row.update({
            "year": year,
            "difficulty": difficulty,
            "success": result is not None,
            "reference_sampling_seed": 42,
            "moving_sampling_seed": 123,
            "ransac_seed": SEED,
            "source_count": len(source["points"]),
            "target_count": len(target["points"]),
            "candidate_correspondences": len(indices),
            "mean_descriptor_distance": distances.mean(),
            "forward_rotation_x": angles[0],
            "forward_rotation_y": angles[1],
            "forward_rotation_z": angles[2],
            "forward_translation_x": translation[0],
            "forward_translation_y": translation[1],
            "forward_translation_z": translation[2],
            "iterations": result["iterations"] if result else np.nan,
            "inlier_ratio": result["inlier_ratio"] if result else np.nan,
            "inlier_rmse": result["rmse"] if result else np.nan,
            "preprocessing_seconds": preprocessing_time,
            "extraction_seconds": extraction_time,
            "matching_seconds": matching_time,
            "ransac_seconds": ransac_time
        })

        row.update(errors)

        for metric, value in before.items():
            row[f"before_{metric}"] = value

        for metric, value in after.items():
            row[f"after_{metric}"] = value

        add_transform(row, R_true, t_true, "true_")
        add_transform(row, R_est, t_est, "estimated_")

        save_results(OUTPUT / "registration_recovery.csv", row)

        if result is None:
            continue

        print(f"Inlier ratio: {result['inlier_ratio']:.2%}")
        print(f"Rotation error: {errors['rotation_error_degrees']:.6f} degrees")
        print(f"Translation error: {errors['translation_error']:.6f}")
        print(f"Absolute point recovery RMSE: {errors['point_rmse']:.6f}")
        print(f"Point recovery P95: {errors['point_p95']:.6f}")
        print(f"Point recovery maximum: {errors['point_max']:.6f}")
        print(f"Nearest-neighbor RMSE: {after['rmse']:.6f}")
        print(f"Final overlap: {after['overlap']:.2%}")

        if not args.no_show:
            visualize_alignment(source_fine, target_fine, f"{year} {difficulty}: Before recovery")
            visualize_alignment(recovered, target_fine, f"{year} {difficulty}: After recovery")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("reference", type=int, choices=YEARS, nargs="?")
    parser.add_argument("moving", type=int, choices=YEARS, nargs="?")

    parser.add_argument("--experiment", choices=["temporal", "cycle", "benchmark", "stability", "recovery", "ablation", "all"], default="temporal")
    parser.add_argument("--years", type=int, nargs="+", choices=YEARS, default=YEARS)
    parser.add_argument("--voxel-size", type=float, default=0.05)
    parser.add_argument("--normal-k", type=int, default=30)
    parser.add_argument("--feature-k", type=int, default=200)
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--evaluation-threshold", type=float, default=0.05)
    parser.add_argument("--n-seeds", type=int, default=10)
    parser.add_argument("--output", type=Path, default=OUTPUT / "registration_results.csv")
    parser.add_argument("--no-show", action="store_true")

    args = parser.parse_args()

    if (args.reference is None) != (args.moving is None):
        parser.error("Provide both reference and moving years or neither")

    if args.reference is not None and args.reference == args.moving:
        parser.error("Reference and moving years must differ")

    if args.n_seeds < 1:
        parser.error("Number of seeds must be positive")

    if args.voxel_size <= 0 or args.threshold <= 0 or args.evaluation_threshold <= 0:
        parser.error("Voxel size and thresholds must be positive")

    if args.experiment in ["cycle", "all"] and args.reference is not None:
        parser.error("Cycle and all experiments require all three temporal pairs")

    if args.experiment == "recovery" and args.reference is not None:
        parser.error("Use --years to select recovery survey years")

    OUTPUT.mkdir(parents=True, exist_ok=True)

    pairs = PAIRS if args.reference is None else [(args.reference, args.moving)]

    if args.experiment == "ablation":
        run_ablation()

    if args.experiment in ["temporal", "all"]:
        for reference, moving in pairs:
            run_temporal(reference, moving, args)

    if args.experiment in ["cycle", "all"]:
        run_cycle(args)

    if args.experiment in ["benchmark", "all"]:
        for reference, moving in pairs:
            run_benchmark(reference, moving, args)

    if args.experiment in ["stability", "all"]:
        for reference, moving in pairs:
            run_stability(reference, moving, args)

    if args.experiment in ["recovery", "all"]:
        for year in args.years:
            run_recovery(year, args)

    print("\nRegistration evaluation complete.")

    from experiments.geometry.plot_registration import main as plot_results

    plot_results(["--input", str(OUTPUT), "--no-show"])


ablation_DATA = ROOT / "data/processed/C5"
ablation_OUTPUT = ROOT / "outputs/experiments/segmentation_registration"

ablation_YEARS = [2019, 2020, 2022]
ablation_PAIRS = [(2019, 2020), (2020, 2022), (2019, 2022)]
ablation_CONFIGURATIONS = ["original", "segmented", "isolated"]

ablation_N_EVAL_POINTS = 100_000
ablation_OVERLAP_THRESHOLD = 0.05
ablation_SEED = 42


def ablation_load_original_frame_mesh(year, configuration):
    """Load a mesh and restore its original coordinate frame."""
    registered = ablation_DATA / "registered/reference_2019"
    prefix = f"C5_{year}_to_2019"

    if configuration == "original":
        path = registered / f"{prefix}.ply"
    elif configuration == "segmented":
        path = ablation_DATA / "segmented/reference_2019" / f"{prefix}_reef.ply"
    elif configuration == "isolated":
        path = ablation_DATA / "isolated/reference_2019" / f"{prefix}_reef.ply"
    else:
        raise ValueError(f"Unknown configuration: {configuration}")

    mesh = load_mesh(path)

    # undo the previously estimated registration transformation
    if year != 2019:
        transform = np.load(registered / f"{prefix}_transform.npy")
        mesh.transform(np.linalg.inv(transform))

    return mesh


def ablation_transform_points(points, transform):
    """Apply a homogeneous rigid transformation to points."""
    return points @ transform[:3, :3].T + transform[:3, 3]


def ablation_evaluate_alignment(source, target, transform, threshold=ablation_OVERLAP_THRESHOLD):
    """Calculate symmetric nearest-neighbor alignment metrics."""
    transformed = ablation_transform_points(source, transform)

    source_tree = cKDTree(transformed)
    target_tree = cKDTree(target)

    forward, _ = target_tree.query(transformed, k=1, workers=-1)
    backward, _ = source_tree.query(target, k=1, workers=-1)

    distances = np.concatenate([forward, backward])

    return {
        "rmse": float(np.sqrt(np.mean(distances ** 2))),
        "mean": float(np.mean(distances)),
        "median": float(np.median(distances)),
        "p95": float(np.percentile(distances, 95)),
        "overlap": float(100 * np.mean(distances <= threshold)),
        "forward_overlap": float(100 * np.mean(forward <= threshold)),
        "backward_overlap": float(100 * np.mean(backward <= threshold))
    }


def ablation_prepare_evaluation_clouds():
    """Sample identical isolated reef geometry for all configurations."""
    clouds = {}

    for year in ablation_YEARS:
        mesh = ablation_load_original_frame_mesh(year, "isolated")

        vertices = np.asarray(mesh.vertices)
        triangles = np.asarray(mesh.triangles)

        clouds[year] = sample_surface(vertices, triangles, ablation_N_EVAL_POINTS, ablation_SEED)

        del mesh

    return clouds


def ablation_prepare_configuration(configuration):
    """Preprocess all meshes belonging to one registration configuration."""
    prepared = {}
    preparation_times = {}

    for year in ablation_YEARS:
        print(f"Preparing {configuration}: {year}", flush=True)

        mesh = ablation_load_original_frame_mesh(year, configuration)

        start = perf_counter()
        prepared[year] = prepare_mesh(mesh, seed=ablation_SEED)
        preparation_times[year] = perf_counter() - start

        print(f"Preparation runtime: {preparation_times[year]:.2f}s")

        del mesh

    return prepared, preparation_times


def ablation_evaluate_pair(before, after, configuration, prepared, evaluation_clouds, preparation_times):
    """Register a temporal pair and evaluate it on isolated reef geometry."""
    source = evaluation_clouds[after]
    target = evaluation_clouds[before]

    print(f"\nRegistering {after} to {before}: {configuration}", flush=True)

    start = perf_counter()
    result = register_clouds(prepared[after], prepared[before])
    registration_time = perf_counter() - start

    # evaluate every configuration using identical geometry
    initial = ablation_evaluate_alignment(source, target, np.eye(4))
    coarse = ablation_evaluate_alignment(source, target, result["T_ransac"])
    final = ablation_evaluate_alignment(source, target, result["T"])

    row = {
        "configuration": configuration,
        "before": before,
        "after": after,
        "ransac_inlier_ratio": result["ransac"]["inlier_ratio"],
        "ransac_iterations": result["ransac"]["iterations"],
        "icp_iterations": result["icp"]["iterations"],
        "icp_converged": result["icp"]["converged"],
        "preparation_time": preparation_times[before] + preparation_times[after],
        "registration_time": registration_time
    }

    for stage, metrics in [("initial", initial), ("ransac", coarse), ("icp", final)]:
        for name, value in metrics.items():
            row[f"{stage}_{name}"] = value

    row["rmse_reduction_pct"] = 100 * (initial["rmse"] - final["rmse"]) / initial["rmse"] if initial["rmse"] > 0 else 0.0

    print(f"Initial RMSE: {initial['rmse']:.6f}")
    print(f"RANSAC RMSE: {coarse['rmse']:.6f}")
    print(f"ICP RMSE: {final['rmse']:.6f}")
    print(f"Initial overlap: {initial['overlap']:.2f}%")
    print(f"RANSAC overlap: {coarse['overlap']:.2f}%")
    print(f"ICP overlap: {final['overlap']:.2f}%")
    print(f"RANSAC inlier ratio: {100 * row['ransac_inlier_ratio']:.2f}%")
    print(f"ICP converged: {row['icp_converged']}")
    print(f"Registration runtime: {registration_time:.2f}s")

    return row, result["T"]


def ablation_evaluate_cycle(transforms, points):
    """Measure consistency across independently estimated temporal transformations."""
    t_2020_2019 = transforms[(2019, 2020)]
    t_2022_2020 = transforms[(2020, 2022)]
    t_2022_2019 = transforms[(2019, 2022)]

    # compose the indirect and inverse direct transformations
    cycle = np.linalg.inv(t_2022_2019) @ t_2020_2019 @ t_2022_2020

    rotation_error = np.degrees(Rotation.from_matrix(cycle[:3, :3]).magnitude())
    translation_error = np.linalg.norm(cycle[:3, 3])

    recovered = ablation_transform_points(points, cycle)
    point_rmse = np.sqrt(np.mean(np.sum((recovered - points) ** 2, axis=1)))

    return {
        "cycle_rotation_error": float(rotation_error),
        "cycle_translation_error": float(translation_error),
        "cycle_point_rmse": float(point_rmse)
    }


def ablation_compare_transformations(transforms, evaluation_clouds):
    """Measure transformation differences relative to the original configuration."""
    rows = []

    for configuration in ["segmented", "isolated"]:
        for before, after in ablation_PAIRS:
            baseline = transforms["original"][(before, after)]
            alternative = transforms[configuration][(before, after)]

            relative = alternative @ np.linalg.inv(baseline)

            rotation = np.degrees(Rotation.from_matrix(relative[:3, :3]).magnitude())
            translation = np.linalg.norm(relative[:3, 3])

            points = evaluation_clouds[after]
            baseline_points = ablation_transform_points(points, baseline)
            alternative_points = ablation_transform_points(points, alternative)

            displacement = np.linalg.norm(baseline_points - alternative_points, axis=1)

            rows.append({
                "configuration": configuration,
                "before": before,
                "after": after,
                "rotation_difference": float(rotation),
                "translation_difference": float(translation),
                "point_displacement_rmse": float(np.sqrt(np.mean(displacement ** 2)))
            })

    return pd.DataFrame(rows)


def run_ablation():
    ablation_OUTPUT.mkdir(parents=True, exist_ok=True)

    evaluation_clouds = ablation_prepare_evaluation_clouds()

    rows = []
    cycle_rows = []
    all_transforms = {}

    for configuration in ablation_CONFIGURATIONS:
        print(f"\n{'=' * 60}")
        print(f"Configuration: {configuration}")
        print(f"{'=' * 60}")

        prepared, preparation_times = ablation_prepare_configuration(configuration)

        transforms = {}

        for before, after in ablation_PAIRS:
            row, transform = ablation_evaluate_pair(before, after, configuration, prepared, evaluation_clouds, preparation_times)

            rows.append(row)
            transforms[(before, after)] = transform

            np.save(ablation_OUTPUT / f"{configuration}_{after}_to_{before}.npy", transform)

        cycle = ablation_evaluate_cycle(transforms, evaluation_clouds[2022])
        cycle["configuration"] = configuration

        cycle_rows.append(cycle)
        all_transforms[configuration] = transforms

        print("\nCycle consistency")
        print(f"Rotation error: {cycle['cycle_rotation_error']:.6f} degrees")
        print(f"Translation error: {cycle['cycle_translation_error']:.6f}")
        print(f"Point recovery RMSE: {cycle['cycle_point_rmse']:.6f}")

        del prepared

    results = pd.DataFrame(rows)
    cycles = pd.DataFrame(cycle_rows)
    differences = ablation_compare_transformations(all_transforms, evaluation_clouds)

    results.to_csv(ablation_OUTPUT / "registration_results.csv", index=False)
    cycles.to_csv(ablation_OUTPUT / "cycle_consistency.csv", index=False)
    differences.to_csv(ablation_OUTPUT / "transformation_differences.csv", index=False)

    summary = results.groupby("configuration")[["ransac_rmse", "icp_rmse", "ransac_overlap", "icp_overlap", "ransac_inlier_ratio", "registration_time"]].mean()

    summary.to_csv(ablation_OUTPUT / "summary.csv")

    print("\nRegistration summary")
    print(summary.round(6).to_string())

    print("\nCycle consistency summary")
    print(cycles.round(6).to_string(index=False))

    print("\nTransformation differences")
    print(differences.round(6).to_string(index=False))

    print(f"\nResults saved to {ablation_OUTPUT}")




if __name__ == "__main__":
    main()
