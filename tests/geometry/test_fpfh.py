import argparse
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from reefvision.geometry.io import load_point_cloud
from reefvision.geometry.features import find_neighbors, compute_spfh, compute_fpfh, extract_fpfh


def validate_descriptors(descriptors):
    """Validate FPFH dimensions and numerical properties."""
    assert descriptors.ndim == 2
    assert descriptors.shape[1] == 33
    assert np.isfinite(descriptors).all()
    assert np.all(descriptors >= 0)

    # validate individual histogram sums
    sums = descriptors.reshape(-1, 3, 11).sum(axis=2)
    full = np.all(np.isclose(sums, 200), axis=1)
    partial = np.all(np.isclose(sums, 100), axis=1)
    empty = np.all(np.isclose(sums, 0), axis=1)

    assert np.all(full | partial | empty)

    print(f"Full descriptors: {np.sum(full):,}")
    print(f"Partial descriptors: {np.sum(partial):,}")
    print(f"Empty descriptors: {np.sum(empty):,}")


def test_weighted_aggregation():
    """Validate inverse-distance weighted histogram aggregation."""
    spfh = np.zeros((3, 33))
    spfh[0, [5, 16, 27]] = 100
    spfh[1, [2, 13, 24]] = 100
    spfh[2, [8, 19, 30]] = 100

    neighbors = np.array([[1, 2], [0, 2], [0, 1]])
    distances = np.array([[1., 2.], [1., 3.], [2., 3.]])

    descriptors = compute_fpfh(spfh, distances, neighbors)

    # calculate analytical weighted descriptor
    expected = spfh[0] + (2 / 3) * spfh[1] + (1 / 3) * spfh[2]

    assert np.allclose(descriptors[0], expected)

    print("\nWeighted aggregation")
    print(f"Maximum error: {np.max(np.abs(descriptors[0] - expected)):.8f}")
    print("Weighted aggregation validation passed.")


def test_plane():
    """Validate FPFH descriptors on a planar surface."""
    rng = np.random.default_rng(42)
    points = rng.uniform(-1, 1, (1000, 3))
    points[:, 2] = 0
    normals = np.tile([0., 0., 1.], (len(points), 1))

    descriptors = extract_fpfh(points, normals, k=30)

    # all histogram weight should occupy central bins
    expected = np.zeros(33)
    expected[[5, 16, 27]] = 200

    assert np.allclose(descriptors, expected)

    print("\nPlanar surface")
    validate_descriptors(descriptors)
    print("Planar FPFH validation passed.")


def test_rigid_invariance():
    """Validate FPFH invariance under rigid transformations."""
    rng = np.random.default_rng(42)
    points = rng.normal(size=(1000, 3))
    normals = rng.normal(size=(1000, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)

    original = extract_fpfh(points, normals, k=30)

    # apply rigid transformation
    rotation = Rotation.from_euler("xyz", [30, 45, 60], degrees=True).as_matrix()
    transformed_points = points @ rotation.T + np.array([2., -3., 5.])
    transformed_normals = normals @ rotation.T

    transformed = extract_fpfh(transformed_points, transformed_normals, k=30)

    errors = np.abs(original - transformed)

    assert np.allclose(original, transformed, atol=1e-10)

    print("\nRigid transformation")
    print(f"Mean descriptor error: {errors.mean():.8f}")
    print(f"Max descriptor error: {errors.max():.8f}")
    print("Rigid invariance validation passed.")


def test_degenerate_neighbors():
    """Validate aggregation with empty descriptors and zero distances."""
    spfh = np.zeros((3, 33))
    spfh[0, [5, 16, 27]] = 100
    spfh[1, [2, 13, 24]] = 100

    neighbors = np.array([[1, 2], [0, 2], [0, 1]])
    distances = np.array([[0., 1.], [1., 1.], [1., 2.]])

    descriptors = compute_fpfh(spfh, distances, neighbors)

    assert np.allclose(descriptors[0], spfh[0])
    assert np.allclose(descriptors[1], spfh[1] + spfh[0])
    assert np.allclose(descriptors[2], (2 / 3) * spfh[0] + (1 / 3) * spfh[1])

    print("\nDegenerate neighborhoods")
    validate_descriptors(descriptors)
    print("Degenerate neighborhood validation passed.")


def test_reef(year, k):
    """Evaluate FPFH descriptors on a preprocessed reef point cloud."""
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

    # calculate SPFH
    start = time.perf_counter()
    spfh = compute_spfh(points, normals, neighbors)
    print(f"SPFH computation time: {time.perf_counter() - start:.4f} seconds")

    # calculate FPFH
    start = time.perf_counter()
    fpfh = compute_fpfh(spfh, distances, neighbors)
    print(f"FPFH aggregation time: {time.perf_counter() - start:.4f} seconds")

    validate_descriptors(fpfh)

    # measure effect of neighboring descriptors
    differences = np.linalg.norm(fpfh / 2 - spfh, axis=1)

    print(f"Descriptor shape: {fpfh.shape}")
    print(f"Descriptor memory: {fpfh.nbytes / 1e6:.2f} MB")
    print(f"Mean normalized SPFH-FPFH difference: {differences.mean():.6f}")
    print(f"P95 normalized SPFH-FPFH difference: {np.percentile(differences, 95):.6f}")
    print("Reef FPFH validation passed.")


def main():
    """Validate FPFH feature extraction."""
    parser = argparse.ArgumentParser()
    parser.add_argument("year", nargs="?", choices=["2019", "2020", "2022"])
    parser.add_argument("--k", type=int, default=30)
    args = parser.parse_args()

    test_weighted_aggregation()
    test_plane()
    test_rigid_invariance()
    test_degenerate_neighbors()

    if args.year:
        test_reef(args.year, args.k)

    print("\nAll FPFH validation checks passed.")


if __name__ == "__main__":
    main()