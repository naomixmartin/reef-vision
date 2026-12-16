from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from reefvision.geometry.io import load_mesh
from reefvision.geometry.preprocessing import sample_surface
from reefvision.geometry.registration_pipeline import prepare_mesh, register_clouds


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed/C5"
OUTPUT = ROOT / "outputs/experiments/segmentation_registration"

YEARS = [2019, 2020, 2022]
PAIRS = [(2019, 2020), (2020, 2022), (2019, 2022)]
CONFIGURATIONS = ["original", "segmented", "isolated"]

N_EVAL_POINTS = 100_000
OVERLAP_THRESHOLD = 0.05
SEED = 42


def load_original_frame_mesh(year, configuration):
    """Load a mesh and restore its original coordinate frame."""
    registered = DATA / "registered/reference_2019"
    prefix = f"C5_{year}_to_2019"

    if configuration == "original":
        path = registered / f"{prefix}.ply"
    elif configuration == "segmented":
        path = DATA / "segmented/reference_2019" / f"{prefix}_reef.ply"
    elif configuration == "isolated":
        path = DATA / "isolated/reference_2019" / f"{prefix}_reef.ply"
    else:
        raise ValueError(f"Unknown configuration: {configuration}")

    mesh = load_mesh(path)

    # undo the previously estimated registration transformation
    if year != 2019:
        transform = np.load(registered / f"{prefix}_transform.npy")
        mesh.transform(np.linalg.inv(transform))

    return mesh


def transform_points(points, transform):
    """Apply a homogeneous rigid transformation to points."""
    return points @ transform[:3, :3].T + transform[:3, 3]


def evaluate_alignment(source, target, transform, threshold=OVERLAP_THRESHOLD):
    """Calculate symmetric nearest-neighbor alignment metrics."""
    transformed = transform_points(source, transform)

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


def prepare_evaluation_clouds():
    """Sample identical isolated reef geometry for all configurations."""
    clouds = {}

    for year in YEARS:
        mesh = load_original_frame_mesh(year, "isolated")

        vertices = np.asarray(mesh.vertices)
        triangles = np.asarray(mesh.triangles)

        clouds[year] = sample_surface(vertices, triangles, N_EVAL_POINTS, SEED)

        del mesh

    return clouds


def prepare_configuration(configuration):
    """Preprocess all meshes belonging to one registration configuration."""
    prepared = {}
    preparation_times = {}

    for year in YEARS:
        print(f"Preparing {configuration}: {year}", flush=True)

        mesh = load_original_frame_mesh(year, configuration)

        start = perf_counter()
        prepared[year] = prepare_mesh(mesh, seed=SEED)
        preparation_times[year] = perf_counter() - start

        print(f"Preparation runtime: {preparation_times[year]:.2f}s")

        del mesh

    return prepared, preparation_times


def evaluate_pair(before, after, configuration, prepared, evaluation_clouds, preparation_times):
    """Register a temporal pair and evaluate it on isolated reef geometry."""
    source = evaluation_clouds[after]
    target = evaluation_clouds[before]

    print(f"\nRegistering {after} to {before}: {configuration}", flush=True)

    start = perf_counter()
    result = register_clouds(prepared[after], prepared[before])
    registration_time = perf_counter() - start

    # evaluate every configuration using identical geometry
    initial = evaluate_alignment(source, target, np.eye(4))
    coarse = evaluate_alignment(source, target, result["T_ransac"])
    final = evaluate_alignment(source, target, result["T"])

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


def evaluate_cycle(transforms, points):
    """Measure consistency across independently estimated temporal transformations."""
    t_2020_2019 = transforms[(2019, 2020)]
    t_2022_2020 = transforms[(2020, 2022)]
    t_2022_2019 = transforms[(2019, 2022)]

    # compose the indirect and inverse direct transformations
    cycle = np.linalg.inv(t_2022_2019) @ t_2020_2019 @ t_2022_2020

    rotation_error = np.degrees(Rotation.from_matrix(cycle[:3, :3]).magnitude())
    translation_error = np.linalg.norm(cycle[:3, 3])

    recovered = transform_points(points, cycle)
    point_rmse = np.sqrt(np.mean(np.sum((recovered - points) ** 2, axis=1)))

    return {
        "cycle_rotation_error": float(rotation_error),
        "cycle_translation_error": float(translation_error),
        "cycle_point_rmse": float(point_rmse)
    }


def compare_transformations(transforms, evaluation_clouds):
    """Measure transformation differences relative to the original configuration."""
    rows = []

    for configuration in ["segmented", "isolated"]:
        for before, after in PAIRS:
            baseline = transforms["original"][(before, after)]
            alternative = transforms[configuration][(before, after)]

            relative = alternative @ np.linalg.inv(baseline)

            rotation = np.degrees(Rotation.from_matrix(relative[:3, :3]).magnitude())
            translation = np.linalg.norm(relative[:3, 3])

            points = evaluation_clouds[after]
            baseline_points = transform_points(points, baseline)
            alternative_points = transform_points(points, alternative)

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


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    evaluation_clouds = prepare_evaluation_clouds()

    rows = []
    cycle_rows = []
    all_transforms = {}

    for configuration in CONFIGURATIONS:
        print(f"\n{'=' * 60}")
        print(f"Configuration: {configuration}")
        print(f"{'=' * 60}")

        prepared, preparation_times = prepare_configuration(configuration)

        transforms = {}

        for before, after in PAIRS:
            row, transform = evaluate_pair(before, after, configuration, prepared, evaluation_clouds, preparation_times)

            rows.append(row)
            transforms[(before, after)] = transform

            np.save(OUTPUT / f"{configuration}_{after}_to_{before}.npy", transform)

        cycle = evaluate_cycle(transforms, evaluation_clouds[2022])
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
    differences = compare_transformations(all_transforms, evaluation_clouds)

    results.to_csv(OUTPUT / "registration_results.csv", index=False)
    cycles.to_csv(OUTPUT / "cycle_consistency.csv", index=False)
    differences.to_csv(OUTPUT / "transformation_differences.csv", index=False)

    summary = results.groupby("configuration")[["ransac_rmse", "icp_rmse", "ransac_overlap", "icp_overlap", "ransac_inlier_ratio", "registration_time"]].mean()

    summary.to_csv(OUTPUT / "summary.csv")

    print("\nRegistration summary")
    print(summary.round(6).to_string())

    print("\nCycle consistency summary")
    print(cycles.round(6).to_string(index=False))

    print("\nTransformation differences")
    print(differences.round(6).to_string(index=False))

    print(f"\nResults saved to {OUTPUT}")


if __name__ == "__main__":
    main()