import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[2]
YEARS = (2019, 2020, 2022)
PAIRS = ((2019, 2020), (2019, 2022), (2020, 2022))
THRESHOLDS = (0.02, 0.03, 0.05)


def transform(points, matrix):
    """Apply a rigid transformation to row-vector points."""
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def prepare_mesh(path, seed, n_points, n_eval):
    """Sample raw geometry and prepare a normal-oriented ICP cloud."""
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(str(path))
    if mesh.is_empty() or not mesh.has_triangles():
        raise ValueError(f"Invalid mesh: {path}")
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    o3d.utility.random.seed(seed)
    sampled = mesh.sample_points_uniformly(number_of_points=n_points)
    del mesh

    rng = np.random.default_rng(seed)
    evaluation = np.asarray(sampled.points)[rng.choice(n_points, n_eval, replace=False)].copy()
    cloud = sampled.voxel_down_sample(0.005)
    reference_normals = np.asarray(cloud.normals).copy()
    del sampled
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=10))
    points = np.asarray(cloud.points).copy()
    normals = np.asarray(cloud.normals).copy()
    valid = np.isfinite(reference_normals).all(axis=1) & (np.linalg.norm(reference_normals, axis=1) > 1e-12)
    if not valid.any():
        raise ValueError(f"No valid reference normals: {path}")
    if not valid.all():
        _, indices = cKDTree(points[valid]).query(points[~valid])
        reference_normals[~valid] = reference_normals[valid][indices]
    normals[np.einsum('ij,ij->i', normals, reference_normals) < 0] *= -1
    return evaluation, points, normals


def identity_icp(source, source_normals, target, target_normals):
    """Run a diagnostic point-to-plane ICP baseline from identity."""
    matrix = np.eye(4)
    tree = cKDTree(target)
    reason = 'iteration_limit'
    start = perf_counter()

    def correspondences():
        moved = transform(source, matrix)
        normals = source_normals @ matrix[:3, :3].T
        distances, indices = tree.query(moved, workers=-1)
        agreement = np.einsum('ij,ij->i', normals, target_normals[indices])
        keep = (distances <= 0.03) & (agreement >= np.cos(np.deg2rad(45)))
        return moved, distances, indices, keep

    for iteration in range(1, 51):
        moved, _, indices, keep = correspondences()
        if keep.sum() < 6:
            reason = 'insufficient_correspondences'
            break
        p = moved[keep]
        q = target[indices[keep]]
        n = target_normals[indices[keep]]
        # center the linearization to improve conditioning for distant origins
        center = p.mean(axis=0)
        a = np.column_stack((np.cross(p - center, n), n))
        b = np.einsum('ij,ij->i', q - p, n)
        delta, _, rank, _ = np.linalg.lstsq(a, b, rcond=None)
        if rank < 6 or not np.isfinite(delta).all():
            reason = 'degenerate_geometry'
            break
        update = np.eye(4)
        update[:3, :3] = Rotation.from_rotvec(delta[:3]).as_matrix()
        update[:3, 3] = center + delta[3:] - update[:3, :3] @ center
        matrix = update @ matrix
        if np.linalg.norm(delta[:3]) < 1e-6 and np.linalg.norm(update[:3, 3]) < 1e-6:
            reason = 'converged'
            break

    _, distances, _, keep = correspondences()
    diagnostics = {'icp_converged': reason == 'converged', 'icp_stop_reason': reason, 'icp_iterations': iteration, 'icp_fitness': float(keep.mean()), 'icp_rmse': float(np.sqrt(np.mean(distances[keep] ** 2))) if keep.any() else None, 'icp_time': perf_counter() - start}
    return matrix, diagnostics


def evaluate(source, target, source_tree, target_tree, matrix):
    """Evaluate bidirectional distances using identical raw surface samples."""
    forward = target_tree.query(transform(source, matrix), workers=-1)[0]
    backward = source_tree.query(transform(target, np.linalg.inv(matrix)), workers=-1)[0]
    distances = np.concatenate((forward, backward))
    result = {'symmetric_rmse': float(np.sqrt(np.mean(distances ** 2))), 'rotation_deg': float(Rotation.from_matrix(matrix[:3, :3]).magnitude() * 180 / np.pi), 'translation': float(np.linalg.norm(matrix[:3, 3]))}
    for threshold in THRESHOLDS:
        suffix = f'{threshold:.2f}'.replace('.', 'p')
        keep = distances <= threshold
        result[f'overlap_{suffix}'] = float(keep.mean())
        result[f'overlap_rmse_{suffix}'] = float(np.sqrt(np.mean(distances[keep] ** 2))) if keep.any() else None
    return result


def run_reef(reef, n_points, n_eval, seed):
    """Compare saved transformations and a fresh identity ICP baseline."""
    from reefvision.geometry.dataset import mesh_paths

    directory = ROOT / 'data/processed' / reef / 'registered/reference_2019'
    records = {}
    for year in YEARS[1:]:
        with open(directory / f'{reef}_{year}_to_2019_registration.json') as file:
            records[year] = json.load(file)
    paths = mesh_paths(reef)
    samples = {}
    for year in YEARS:
        print(f'Preparing {reef} {year}', flush=True)
        samples[year] = prepare_mesh(paths[year], seed + year, n_points, n_eval)
    trees = {year: cKDTree(samples[year][0]) for year in YEARS}
    rows = []
    matrices = {}
    for reference, moving in PAIRS:
        source, sp, sn = samples[moving]
        target, tp, tn = samples[reference]
        key = f'{moving}_to_{reference}'
        matrices[key] = {}
        baseline, diagnostics = identity_icp(sp, sn, tp, tn)
        for method, field in [('identity', None), ('ransac', 'T_ransac'), ('ransac_icp', 'T_final'), ('identity_icp', None)]:
            extra = {}
            if method == 'identity':
                matrix = np.eye(4)
            elif method == 'identity_icp':
                matrix = baseline
                extra = diagnostics
            else:
                matrix = np.asarray(records[moving][field], dtype=float)
                if reference != 2019:
                    matrix = np.linalg.inv(np.asarray(records[reference][field], dtype=float)) @ matrix
                elif method == 'ransac_icp':
                    extra = {k: v for k, v in records[moving].items() if k.startswith('icp_')}
            if not np.isfinite(matrix).all():
                raise ValueError(f'Nonfinite transformation: {reef} {key} {method}')
            row = {'reef': reef, 'reference': reference, 'moving': moving, 'method': method, 'composed': reference != 2019 and field is not None, **evaluate(source, target, trees[moving], trees[reference], matrix), **extra}
            rows.append(row)
            matrices[key][method] = matrix.tolist()
            print(f'{reef} {key} {method:15s} RMSE={row["symmetric_rmse"]:.5f} overlap@0.03={row["overlap_0p03"]:.2%}', flush=True)
    output = ROOT / 'outputs/experiments/registration_alignment' / reef
    output.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(output / 'summary.csv', 'w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with open(output / 'transformations.json', 'w') as file:
        json.dump({'seed': seed, 'n_points': n_points, 'n_eval': n_eval, 'transformations': matrices}, file, indent=2)
    print(f'Saved {output / "summary.csv"}', flush=True)


def main():
    from reefvision.geometry.dataset import REEFS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reef', choices=[*REEFS, 'all'], default='C1')
    parser.add_argument('--n-points', type=int, default=500000)
    parser.add_argument('--n-eval', type=int, default=100000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.n_eval <= args.n_points:
        parser.error('Require 0 < n-eval <= n-points')
    for reef in REEFS if args.reef == 'all' else [args.reef]:
        run_reef(reef, args.n_points, args.n_eval, args.seed)


if __name__ == '__main__':
    main()
