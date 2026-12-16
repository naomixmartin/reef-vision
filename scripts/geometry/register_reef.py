import argparse
import copy
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import open3d as o3d

from reefvision.geometry.io import load_mesh, save_point_cloud
from reefvision.geometry.registration_pipeline import prepare_mesh, register_clouds, transform_cloud, make_transform
from reefvision.geometry.dataset import REEFS, mesh_paths
from reefvision.geometry.analysis_geometry import add_geometry_flags, geometry_paths


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "data/processed/C5/registered"



YEARS = [2019, 2020, 2022]


def get_mesh(year, paths):
    """Load an original reef mesh with vertex normals."""
    mesh = load_mesh(paths[year])

    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()

    return mesh


def save_registered_data(mesh, cloud, T, year, reference, output, reef):
    """Save a registered full-resolution mesh and fine point cloud."""
    prefix = f"{reef}_{year}_to_{reference}"

    # preserve the original mesh
    registered_mesh = copy.deepcopy(mesh)
    registered_mesh.transform(T)

    mesh_path = output / f"{prefix}.ply"
    cloud_path = output / f"{prefix}.npz"

    success = o3d.io.write_triangle_mesh(str(mesh_path), registered_mesh)

    if not success:
        raise RuntimeError(f"Failed to save mesh: {mesh_path}")

    registered_cloud = transform_cloud(cloud, T[:3, :3], T[:3, 3])
    registered_cloud["year"] = year
    registered_cloud["reference_year"] = reference
    registered_cloud["T"] = T

    save_point_cloud(cloud_path, registered_cloud)

    np.save(output / f"{prefix}_transform.npy", T)

    print(f"Saved mesh: {mesh_path.name}")
    print(f"Saved cloud: {cloud_path.name}")


def save_registration_summary(result, year, reference, output, reef):
    """Save transformation matrices and registration diagnostics."""
    summary = {
        "reef": reef,
        "moving_year": year,
        "reference_year": reference,
        "transformation_direction": "moving_to_reference",
        "T_ransac": result["T_ransac"].tolist(),
        "T_final": result["T"].tolist(),
        "ransac_success": result["ransac"]["success"],
        "icp_stop_reason": result["icp"]["stop_reason"],
        "ransac_inlier_ratio": float(result["ransac"]["inlier_ratio"]),
        "ransac_iterations": int(result["ransac"]["iterations"]),
        "ransac_rmse": float(result["ransac"]["rmse"]) if np.isfinite(result["ransac"]["rmse"]) else None,
        "icp_converged": bool(result["icp"]["converged"]),
        "icp_iterations": int(result["icp"]["iterations"]),
        "icp_fitness": float(result["icp"]["fitness"]),
        "icp_rmse": float(result["icp"]["rmse"]) if np.isfinite(result["icp"]["rmse"]) else None,
        "matching_time": result["matching_time"],
        "ransac_time": result["ransac_time"],
        "icp_time": result["icp_time"]
    }

    path = output / f"{reef}_{year}_to_{reference}_registration.json"

    with open(path, "w") as file:
        json.dump(summary, file, indent=4)


def print_registration(result):
    """Print registration diagnostics."""
    print("\nRANSAC")
    print(f"Inlier ratio: {result['ransac']['inlier_ratio'] * 100:.2f}%")
    print(f"Iterations: {result['ransac']['iterations']}")
    print(f"Runtime: {result['ransac_time']:.4f}s")

    print("\nICP")
    print(f"Converged: {result['icp']['converged']}")
    print(f"Iterations: {result['icp']['iterations']}")
    print(f"Fitness: {result['icp']['fitness'] * 100:.2f}%")
    print(f"Correspondence RMSE: {result['icp']['rmse']:.6f}")
    print(f"Runtime: {result['icp_time']:.4f}s")

    print("\nFinal transformation:")
    print(result["T"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=int, choices=YEARS, default=2019)
    parser.add_argument("--years", nargs="+", type=int, choices=YEARS, default=YEARS)
    parser.add_argument("--reef", choices=REEFS, default="C5")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--removal-threshold", type=float, default=0.08)
    parser.add_argument("--normal-angle", type=float, default=45)
    parser.add_argument("--max-plane-angle", type=float, default=15)
    parser.add_argument("--n-iterations", type=int, default=5000)
    add_geometry_flags(parser)
    args = parser.parse_args()
    if args.reference != 2019:
        parser.error("Segmentation is validated only in the 2019 reference frame")

    paths = mesh_paths(args.reef)
    output = (args.output or ROOT / "data/processed" / args.reef / "registered") / f"reference_{args.reference}"
    output.mkdir(parents=True, exist_ok=True)

    start = perf_counter()

    # prepare the reference once
    print(f"\nPreparing reference mesh: {args.reference}", flush=True)

    reference_mesh = get_mesh(args.reference, paths)
    target = prepare_mesh(reference_mesh)

    print(f"Coarse points: {len(target['coarse']['points']):,}")
    print(f"Fine points: {len(target['fine']['points']):,}")

    # save the unchanged reference with an identity transformation
    T_identity = make_transform(np.eye(3), np.zeros(3))
    save_registered_data(reference_mesh, target["fine"], T_identity, args.reference, args.reference, output, args.reef)

    for year in dict.fromkeys(args.years):
        if year == args.reference:
            continue

        print(f"\nRegistering {year} to {args.reference}", flush=True)
        print("-" * 60)

        mesh = get_mesh(year, paths)
        source = prepare_mesh(mesh)

        print(f"Coarse points: {len(source['coarse']['points']):,}")
        print(f"Fine points: {len(source['fine']['points']):,}")

        result = register_clouds(source, target)

        print_registration(result)

        if not result["icp"]["converged"]:
            print(f"Warning: ICP did not converge for {year}")

        save_registered_data(mesh, source["fine"], result["T"], year, args.reference, output, args.reef)
        save_registration_summary(result, year, args.reference, output, args.reef)

    if args.segment_seabed or args.isolate_reef:
        geometry_paths(args.reef, args.segment_seabed, args.isolate_reef, tuple(dict.fromkeys([args.reference, *args.years])), registered=output, removal_threshold=args.removal_threshold, normal_angle=args.normal_angle, max_plane_angle=args.max_plane_angle, n_iterations=args.n_iterations)

    print(f"\nTotal pipeline runtime: {perf_counter() - start:.2f}s")
    print(f"Registered data saved to {output}")


if __name__ == "__main__":
    main()