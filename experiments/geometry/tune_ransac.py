"""Evaluate targeted coarse-registration settings using production algorithms."""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from reefvision.geometry import registration_pipeline as production
from reefvision.geometry.dataset import mesh_paths
from reefvision.geometry.io import load_mesh
from reefvision.geometry.preprocessing import sample_surface, voxel_downsample, estimate_normals, orient_normals
from reefvision.geometry.features import extract_fpfh
from reefvision.geometry.matching import match_features
from reefvision.geometry.ransac import ransac_registration


ROOT = Path(__file__).resolve().parents[2]
YEARS = (2019, 2020, 2022)
THRESHOLDS = (0.02, 0.03, 0.05)
# group settings with shared preprocessing and descriptors
# name, samples, voxel size, normal k, feature k, ransac threshold
CONFIGS = (
    ('baseline', 500_000, 0.05, 30, 200, 0.05),
    ('strict_consensus', 500_000, 0.05, 30, 200, 0.025),
    ('relaxed_consensus', 500_000, 0.05, 30, 200, 0.075),
    ('wide_consensus', 500_000, 0.05, 30, 200, 0.10),
    ('broader_features', 500_000, 0.05, 30, 400, 0.05),
    ('local_normals', 500_000, 0.05, 10, 200, 0.05),
    ('smooth_normals', 500_000, 0.05, 50, 200, 0.05),
    ('finer_geometry', 500_000, 0.025, 30, 200, 0.05),
    ('denser_sampling', 1_000_000, 0.05, 30, 200, 0.05),
    ('fine_dense', 1_000_000, 0.025, 30, 200, 0.05),
    ('fine_broad_features', 1_000_000, 0.025, 30, 400, 0.05),
    ('fine_local_features', 1_000_000, 0.025, 20, 100, 0.05),
)

# finer voxel settings: isolate resolution first, then probe broader descriptor support
VOXEL_CONFIGS = (
    ('voxel_020', 500_000, 0.020, 30, 200, 0.05),
    ('voxel_020_broad', 500_000, 0.020, 30, 400, 0.05),
    ('voxel_015', 500_000, 0.015, 30, 200, 0.05),
    ('voxel_010', 500_000, 0.010, 30, 200, 0.05),
    ('voxel_010_broad', 500_000, 0.010, 30, 400, 0.05),
)
OPTIONAL_CONFIGS = (
    ('voxel_005', 500_000, 0.005, 30, 200, 0.05),
)
ALL_CONFIGS = CONFIGS + VOXEL_CONFIGS + OPTIONAL_CONFIGS


def mesh_arrays(path):
    """Read the mesh with the same normal fallback as production."""
    mesh = load_mesh(path)
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    return np.asarray(mesh.vertices).copy(), np.asarray(mesh.triangles).copy(), np.asarray(mesh.vertex_normals).copy()


def preprocess(arrays, samples, voxel, normal_k):
    """Compose the exact production preprocessing operations with cached samples."""
    vertices, _, vertex_normals = arrays
    points = voxel_downsample(samples, voxel)
    normals, variation = estimate_normals(points, normal_k)
    normals = orient_normals(points, normals, vertices, vertex_normals)
    assert points.shape == normals.shape
    assert variation.shape == (len(points),)
    assert np.isfinite(points).all() and np.isfinite(normals).all() and np.isfinite(variation).all()
    assert np.allclose(np.linalg.norm(normals, axis=1), 1)
    return points, normals


def evaluate(source, target, source_tree, target_tree, R, t):
    """Evaluate bidirectional distances on fixed held-out surface samples."""
    forward = target_tree.query(source @ R.T + t, workers=-1)[0]
    backward = source_tree.query((target - t) @ R, workers=-1)[0]
    distances = np.concatenate((forward, backward))
    result = {'rmse': float(np.sqrt(np.mean(distances**2)))}
    for threshold in THRESHOLDS:
        keep = distances <= threshold
        result[f'overlap_{threshold}'] = float(keep.mean())
        result[f'gated_rmse_{threshold}'] = float(np.sqrt(np.mean(distances[keep]**2))) if keep.any() else None
        result[f'forward_overlap_{threshold}'] = float((forward <= threshold).mean())
        result[f'backward_overlap_{threshold}'] = float((backward <= threshold).mean())
    return result


def append_row(path, row):
    """Persist each completed evaluation immediately."""
    exists = path.exists()
    with path.open('a', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reef', choices=['C1', 'C2', 'C3', 'C4', 'C5'], default='C1')
    parser.add_argument('--n-eval', type=int, default=100_000)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--configs', nargs='+', choices=[c[0] for c in ALL_CONFIGS])
    selection.add_argument('--finer-voxels', action='store_true', help='Run only the five new finer-voxel configurations')
    args = parser.parse_args()
    if args.n_eval < 1:
        parser.error('n-eval must be positive')
    expected = (production.N_POINTS, production.COARSE_VOXEL, production.COARSE_NORMAL_K, production.FEATURE_K, production.RANSAC_THRESHOLD)
    if CONFIGS[0][1:] != expected:
        raise RuntimeError(f'Production baseline changed: {expected}; update experiment configurations')
    configs = VOXEL_CONFIGS if args.finer_voxels else CONFIGS if args.configs is None else [c for c in ALL_CONFIGS if c[0] in args.configs]
    output = ROOT / 'outputs/experiments/ransac_tuning' / args.reef / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True)
    settings = {'reef': args.reef, 'seed': production.SEED, 'evaluation_seed': production.SEED + 10000, 'n_eval': args.n_eval, 'evaluation_thresholds': THRESHOLDS, 'distance_power': production.DISTANCE_POWER, 'edge_ratio': production.RANSAC_EDGE_RATIO, 'confidence': production.RANSAC_CONFIDENCE, 'max_iterations': production.RANSAC_ITERATIONS, 'configs': configs}
    (output / 'config.json').write_text(json.dumps(settings, indent=2))
    paths = mesh_paths(args.reef)
    arrays = {year: mesh_arrays(paths[year]) for year in YEARS}
    evaluation = {year: sample_surface(*arrays[year][:2], args.n_eval, production.SEED + 10000 + year) for year in YEARS}
    trees = {year: cKDTree(points) for year, points in evaluation.items()}

    # evaluate saved production poses and identity on the same held-out points
    for year in YEARS[1:]:
        path = ROOT / 'data/processed' / args.reef / 'registered/reference_2019' / f'{args.reef}_{year}_to_2019_registration.json'
        poses = {'identity': np.eye(4)}
        if path.exists():
            saved = json.loads(path.read_text())
            poses.update(production_ransac=np.asarray(saved['T_ransac']), production_icp=np.asarray(saved['T_final']))
        for label, T in poses.items():
            metrics = evaluate(evaluation[year], evaluation[2019], trees[year], trees[2019], T[:3, :3], T[:3, 3])
            append_row(output / 'baselines.csv', {'moving': year, 'reference': 2019, 'method': label, **metrics})

    sample_key = coarse_key = feature_key = None
    sampled, coarse, descriptors, correspondences = {}, {}, {}, {}
    for name, count, voxel, normal_k, feature_k, threshold in configs:
        print(f'\n{name}: samples={count:,}, voxel={voxel}, normal k={normal_k}, FPFH k={feature_k}, threshold={threshold}', flush=True)
        start = perf_counter()
        if sample_key != count:
            sampled = {year: sample_surface(*arrays[year][:2], count, production.SEED) for year in YEARS}
            sample_key = count
        if coarse_key != (count, voxel, normal_k):
            coarse = {year: preprocess(arrays[year], sampled[year], voxel, normal_k) for year in YEARS}
            coarse_key = (count, voxel, normal_k)
        if feature_key != (count, voxel, normal_k, feature_k):
            descriptors.clear()
            correspondences.clear()
            descriptors = {year: extract_fpfh(*coarse[year], k=feature_k, distance_power=production.DISTANCE_POWER) for year in YEARS}
            for year in YEARS[1:]:
                _, indices = match_features(descriptors[year], descriptors[2019])
                correspondences[year] = coarse[2019][0][indices[:, 0]]
            feature_key = (count, voxel, normal_k, feature_k)
        preparation_time = perf_counter() - start
        for year in YEARS[1:]:
            source = coarse[year][0]
            target = correspondences[year]
            start = perf_counter()
            result = ransac_registration(source, target, threshold=threshold, max_iterations=production.RANSAC_ITERATIONS, confidence=production.RANSAC_CONFIDENCE, edge_ratio=production.RANSAC_EDGE_RATIO, seed=production.SEED)
            runtime = perf_counter() - start
            R, t = result['R'], result['t']
            T = production.make_transform(R, t)
            metrics = evaluate(evaluation[year], evaluation[2019], trees[year], trees[2019], R, t)
            # compare all feature consensus values at the original fixed threshold
            residuals = np.linalg.norm(source @ R.T + t - target, axis=1)
            fixed_ratio = float((residuals <= production.RANSAC_THRESHOLD).mean())
            row = {'config': name, 'moving': year, 'reference': 2019, 'samples': count, 'voxel': voxel, 'normal_k': normal_k, 'feature_k': feature_k, 'ransac_threshold': threshold, 'source_points': len(source), 'target_points': len(coarse[2019][0]), 'success': result['success'], 'inlier_ratio': result['inlier_ratio'], 'fixed_threshold_inlier_ratio': fixed_ratio, 'inlier_rmse': result['rmse'] if np.isfinite(result['rmse']) else None, 'iterations': result['iterations'], 'valid_samples': result['valid_samples'], 'ransac_time': runtime, 'config_preparation_time': preparation_time, **metrics}
            # preserve each pose before recording its summary
            np.save(output / f'{name}_{year}_to_2019.npy', T)
            append_row(output / 'summary.csv', row)
            print(f'  {year}->2019: success={result["success"]}, overlap@0.02={metrics["overlap_0.02"]:.2%}, RMSE={metrics["rmse"]:.6f}, valid samples={result["valid_samples"]}', flush=True)
    print(f'\nResults: {output}', flush=True)


if __name__ == '__main__':
    main()
