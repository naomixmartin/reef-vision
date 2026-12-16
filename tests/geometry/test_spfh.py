import argparse
import time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from reefvision.geometry.io import load_point_cloud
from reefvision.geometry.features import find_neighbors, compute_spfh


def validate_descriptors(descriptors):
    """Validate histogram dimensions and numerical properties."""
    assert descriptors.ndim == 2
    assert descriptors.shape[1] == 33
    assert np.isfinite(descriptors).all()
    assert np.all(descriptors >= 0)

    # validate individual histogram sums
    sums = descriptors.reshape(-1, 3, 11).sum(axis=2)
    valid = np.all(np.isclose(sums, 100), axis=1)
    empty = np.all(np.isclose(sums, 0), axis=1)

    assert np.all(valid | empty)

    print(f"Valid descriptors: {np.sum(valid):,}")
    print(f"Empty descriptors: {np.sum(empty):,}")


def test_plane():
    """Validate SPFH descriptors on a planar surface."""
    rng = np.random.default_rng(42)
    points = rng.uniform(-1, 1, (1000, 3))
    points[:, 2] = 0
    normals = np.tile([0., 0., 1.], (len(points), 1))

    _, neighbors = find_neighbors(points, 30)
    descriptors = compute_spfh(points, normals, neighbors)

    # all pairwise features should occupy central bins
    expected = np.zeros(33)
    expected[[5, 16, 27]] = 100

    assert np.allclose(descriptors, expected)

    print("\nPlanar surface")
    validate_descriptors(descriptors)
    print("Planar histogram validation passed.")


def test_rigid_invariance():
    """Validate descriptor invariance under rigid transformations."""
    rng = np.random.default_rng(42)
    points = rng.normal(size=(1000, 3))
    normals = rng.normal(size=(1000, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)

    _, neighbors = find_neighbors(points, 30)
    original = compute_spfh(points, normals, neighbors)

    # apply rigid transformation
    rotation = Rotation.from_euler("xyz", [30, 45, 60], degrees=True).as_matrix()
    transformed_points = points @ rotation.T + np.array([2., -3., 5.])
    transformed_normals = normals @ rotation.T

    _, neighbors = find_neighbors(transformed_points, 30)
    transformed = compute_spfh(transformed_points, transformed_normals, neighbors)

    errors = np.abs(original - transformed)

    assert np.allclose(original, transformed)

    print("\nRigid transformation")
    print(f"Mean descriptor error: {errors.mean():.8f}")
    print(f"Max descriptor error: {errors.max():.8f}")
    print("Rigid invariance validation passed.")


def test_reef(year, k):
    """Evaluate SPFH descriptors on a preprocessed reef point cloud."""
    path = Path(f"data/processed/C5/C5_{year}_n500000_v0.005_k10_s42.npz")
    data = load_point_cloud(path)
    points = data["points"]
    normals = data["normals"]

    print(f"\nC5 {year}")
    print(f"Points: {len(points):,}")
    print(f"Feature neighbors: {k}")

    # find neighbors
    start = time.perf_counter()
    distances, neighbors = find_neighbors(points, k)
    print(f"Neighborhood search time: {time.perf_counter() - start:.4f} seconds")

    # calculate descriptors
    start = time.perf_counter()
    descriptors = compute_spfh(points, normals, neighbors)
    print(f"SPFH computation time: {time.perf_counter() - start:.4f} seconds")

    # validate descriptors
    validate_descriptors(descriptors)

    print(f"Descriptor shape: {descriptors.shape}")
    print(f"Descriptor memory: {descriptors.nbytes / 1e6:.2f} MB")
    print(f"Mean neighborhood radius: {distances[:, -1].mean():.6f}")
    print(f"P95 neighborhood radius: {np.percentile(distances[:, -1], 95):.6f}")
    print("Reef histogram validation passed.")


def main():
    """Validate SPFH feature extraction."""
    parser = argparse.ArgumentParser()
    parser.add_argument("year", nargs="?", choices=["2019", "2020", "2022"])
    parser.add_argument("--k", type=int, default=30)
    args = parser.parse_args()

    test_plane()
    test_rigid_invariance()

    if args.year:
        test_reef(args.year, args.k)

    print("\nAll SPFH validation checks passed.")


if __name__ == "__main__":
    main()