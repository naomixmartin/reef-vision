"""Diagnose coarse reef registration without modifying production outputs."""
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
CONFIGS = ((0.05, 200), (0.05, 50), (0.05, 100), (0.025, 200), (0.10, 200))
THRESHOLD = 0.05


def transform(points, matrix):
    """Apply a rigid transformation to row-vector points."""
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def fit(source, target):
    """Estimate a proper rigid transformation using Kabsch."""
    a, b = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - a).T @ (target - b))
    v = vt.T
    r = v @ np.diag([1., 1., np.linalg.det(v @ u.T)]) @ u.T
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = r, b - r @ a
    return t


def sample(path, count, seed):
    """Independently sample the original mesh, retaining reference normals."""
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(str(path))
    if mesh.is_empty() or not mesh.has_triangles():
        raise ValueError(f'Invalid mesh: {path}')
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    o3d.utility.random.seed(seed)
    cloud = mesh.sample_points_uniformly(number_of_points=count)
    return cloud


def features(cloud, voxel, k):
    """Compute a compiled FPFH diagnostic baseline with oriented PCA normals."""
    import open3d as o3d

    coarse = cloud.voxel_down_sample(voxel)
    points = np.asarray(coarse.points).copy()
    refs = np.asarray(coarse.normals).copy()
    if len(points) <= max(k, 30):
        raise ValueError(f'Not enough coarse points for k={k}: {len(points)}')
    valid = np.isfinite(refs).all(axis=1) & (np.linalg.norm(refs, axis=1) > 1e-12)
    if not valid.any():
        raise ValueError('No valid reference normals')
    if not valid.all():
        refs[~valid] = refs[valid][cKDTree(points[valid]).query(points[~valid])[1]]
    coarse.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=30))
    normals = np.asarray(coarse.normals)
    normals[np.einsum('ij,ij->i', normals, refs) < 0] *= -1
    descriptors = np.asarray(o3d.pipelines.registration.compute_fpfh_feature(coarse, o3d.geometry.KDTreeSearchParamKNN(knn=k)).data).T.copy()
    keep = np.isfinite(descriptors).all(axis=1) & (np.linalg.norm(descriptors, axis=1) > 0)
    return points[keep], descriptors[keep]


def matches(source, target):
    """Return nearest, mutual, and ratio-filtered descriptor matches."""
    distances, indices = cKDTree(target).query(source, k=2, workers=-1)
    reverse = cKDTree(source).query(target, workers=-1)[1]
    i = np.arange(len(source))
    ratio = np.divide(distances[:, 0], distances[:, 1], out=np.ones(len(i)), where=distances[:, 1] > 0)
    mutual = reverse[indices[:, 0]] == i
    return {name: np.column_stack((i[mask], indices[mask, 0])) for name, mask in [('nearest', np.ones(len(i), dtype=bool)), ('mutual', mutual), ('mutual_ratio', mutual & (ratio < 0.9))]}, distances[:, 0], ratio


def geometry(source, target, matrix, stree=None, ttree=None):
    """Compute symmetric distances on fixed independent evaluation samples."""
    stree = cKDTree(source) if stree is None else stree
    ttree = cKDTree(target) if ttree is None else ttree
    d = np.concatenate((ttree.query(transform(source, matrix), workers=1)[0], stree.query(transform(target, np.linalg.inv(matrix)), workers=1)[0]))
    out = {'rmse': float(np.sqrt(np.mean(d*d)))}
    for threshold in (0.02, 0.03, 0.05):
        keep = d <= threshold
        out[f'overlap_{threshold}'] = float(keep.mean())
        out[f'gated_rmse_{threshold}'] = float(np.sqrt(np.mean(d[keep]**2))) if keep.any() else None
    return out


def match_stats(source, target, pairs, matrix):
    """Measure consensus under a specified reference transformation."""
    if not len(pairs):
        return {'match_inlier_ratio': None, 'match_inlier_rmse': None, 'inlier_spread': None}
    a, b = source[pairs[:, 0]], target[pairs[:, 1]]
    d = np.linalg.norm(transform(a, matrix) - b, axis=1)
    keep = d <= THRESHOLD
    # normalized spatial spread of supporting points, not a ground-truth accuracy measure
    extent = np.linalg.norm(np.ptp(source, axis=0))
    spread = np.linalg.norm(np.ptp(a[keep], axis=0)) / extent if keep.any() and extent > 0 else 0.
    return {'match_inlier_ratio': float(keep.mean()), 'match_inlier_rmse': float(np.sqrt(np.mean(d[keep]**2))) if keep.any() else None, 'inlier_spread': float(spread)}


def ransac(source, target, pairs, budget, seed):
    """Search edge-consistent triplets and keep diverse high-consensus hypotheses."""
    if len(pairs) < 3:
        return [], 0
    rng = np.random.default_rng(seed)
    a, b = source[pairs[:, 0]], target[pairs[:, 1]]
    candidates = []
    valid_count = 0
    # fixed budget avoids comparing methods with different adaptive stopping rules
    for start in range(0, budget, 256):
        idx = rng.integers(0, len(pairs), size=(min(256, budget-start), 3))
        x, y = a[idx], b[idx]
        ex = np.linalg.norm(x - np.roll(x, 1, axis=1), axis=2)
        ey = np.linalg.norm(y - np.roll(y, 1, axis=1), axis=2)
        edge = (np.minimum(ex, ey) >= 0.9 * np.maximum(ex, ey)).all(axis=1)
        nonzero = (np.minimum(ex, ey) > 1e-8).all(axis=1)
        area_x = np.linalg.norm(np.cross(x[:,1]-x[:,0], x[:,2]-x[:,0]), axis=1)
        area_y = np.linalg.norm(np.cross(y[:,1]-y[:,0], y[:,2]-y[:,0]), axis=1)
        good = edge & nonzero & (area_x > 1e-3 * ex.max(axis=1)**2) & (area_y > 1e-3 * ey.max(axis=1)**2)
        for p, q in zip(x[good], y[good]):
            valid_count += 1
            matrix = fit(p, q)
            d = np.linalg.norm(transform(a, matrix) - b, axis=1)
            keep = d <= THRESHOLD
            n = int(keep.sum())
            if n < 3:
                continue
            rmse = float(np.sqrt(np.mean(d[keep]**2)))
            if len(candidates) >= 12 and (n, -rmse) <= candidates[-1][:2]:
                continue
            # retain different poses rather than many almost identical hypotheses
            center = source.mean(axis=0)
            duplicate = next((j for j, (_, _, old) in enumerate(candidates) if np.linalg.norm(transform(center, matrix)-transform(center, old)) < 0.02 and Rotation.from_matrix(matrix[:3,:3] @ old[:3,:3].T).magnitude() < np.deg2rad(1)), None)
            if duplicate is not None:
                if (n, -rmse) <= candidates[duplicate][:2]:
                    continue
                candidates.pop(duplicate)
            candidates.append((n, -rmse, matrix))
            candidates.sort(key=lambda item: item[:2], reverse=True)
            candidates = candidates[:12]
    refined = []
    for _, _, matrix in candidates:
        keep = np.linalg.norm(transform(a, matrix)-b, axis=1) <= THRESHOLD
        updated = fit(a[keep], b[keep])
        old = match_stats(source, target, pairs, matrix)
        new = match_stats(source, target, pairs, updated)
        if new['match_inlier_ratio'] > old['match_inlier_ratio'] or (new['match_inlier_ratio'] == old['match_inlier_ratio'] and new['match_inlier_rmse'] is not None and new['match_inlier_rmse'] < old['match_inlier_rmse']):
            matrix = updated
        refined.append(matrix)
    refined.sort(key=lambda m: (match_stats(source,target,pairs,m)['match_inlier_ratio'], -(match_stats(source,target,pairs,m)['match_inlier_rmse'] or 0)), reverse=True)
    return refined, valid_count


def write_csv(path, rows):
    """Write heterogeneous diagnostic rows."""
    if rows:
        with path.open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)


def run(reef, args):
    from reefvision.geometry.dataset import mesh_paths

    output = ROOT / 'outputs/experiments/ransac_diagnostics' / reef
    output.mkdir(parents=True, exist_ok=True)
    paths = mesh_paths(reef)
    clouds = {year: sample(paths[year], args.n_points, args.seed+year) for year in YEARS}
    clouds['synthetic'] = sample(paths[2019], args.n_points, args.seed+9999)
    rng = np.random.default_rng(args.seed)
    evaluation = {year: np.asarray(cloud.points)[rng.choice(args.n_points, args.n_eval, replace=False)].copy() for year, cloud in clouds.items()}
    known = np.eye(4)
    known[:3,:3] = Rotation.from_euler('xyz', [12, -8, 22], degrees=True).as_matrix()
    known[:3,3] = [0.2, -0.3, 0.1]
    # synthetic source is displaced after independent sampling and feature preparation
    evaluation['synthetic'] = transform(evaluation['synthetic'], np.linalg.inv(known))
    pairs_to_test = [(2019, 2020), (2019, 2022), (2020, 2022), (2019, 'synthetic')]
    saved = {}
    for year in YEARS[1:]:
        path = ROOT / 'data/processed' / reef / 'registered/reference_2019' / f'{reef}_{year}_to_2019_registration.json'
        with path.open() as file:
            saved[year] = json.load(file)
    rows, match_rows, matrices = [], [], {}
    for voxel, k in CONFIGS[:1] if args.baseline_only else CONFIGS:
        print(f'{reef}: voxel={voxel}, FPFH k={k}', flush=True)
        prepared = {year: features(cloud, voxel, k) for year, cloud in clouds.items()}
        p, f = prepared['synthetic']
        prepared['synthetic'] = (transform(p, np.linalg.inv(known)), f)
        for reference, moving in pairs_to_test:
            target, tf = prepared[reference]
            source, sf = prepared[moving]
            se, te = evaluation[moving], evaluation[reference]
            stree, ttree = cKDTree(se), cKDTree(te)
            coarse_se, coarse_te = se[:3000], te[:3000]
            ct1, ct2 = cKDTree(coarse_se), cKDTree(coarse_te)
            correspondence_sets, nearest_dist, ratios = matches(sf, tf)
            baselines = {'identity': np.eye(4)}
            if moving == 'synthetic':
                baselines['known'] = known
            else:
                for label, field in [('production_ransac', 'T_ransac'), ('production_icp', 'T_final')]:
                    baselines[label] = np.asarray(saved[moving][field]) if reference == 2019 else np.linalg.inv(np.asarray(saved[reference][field])) @ np.asarray(saved[moving][field])
            base = {'reef': reef, 'reference': reference, 'moving': moving, 'voxel': voxel, 'feature_k': k, 'source_points': len(source), 'target_points': len(target)}
            for method, correspondence in correspondence_sets.items():
                meta = {**base, 'matching': method, 'matches': len(correspondence), 'unique_targets': len(np.unique(correspondence[:,1])), 'median_descriptor_distance': float(np.median(nearest_dist)), 'median_nn_ratio': float(np.median(ratios))}
                for label, matrix in baselines.items():
                    match_rows.append({**meta, 'reference_pose': label, **match_stats(source, target, correspondence, matrix)})
                    if voxel == CONFIGS[0][0] and k == CONFIGS[0][1] and method == 'nearest':
                        rows.append({**meta, 'method': label, 'seed': '', **geometry(se, te, matrix, stree, ttree)})
                for seed in (args.seed, args.seed+1, args.seed+2) if (voxel,k)==CONFIGS[0] and method=='nearest' else (args.seed,):
                    start = perf_counter()
                    candidates, valid_count = ransac(source, target, correspondence, args.iterations, seed)
                    run_meta = {**meta, 'seed': seed, 'valid_triplets': valid_count, 'hypotheses_retained': len(candidates), 'ransac_time': perf_counter()-start}
                    if not candidates:
                        rows.append({**run_meta, 'method': 'diagnostic_failed'})
                        continue
                    # alternate scoring ranks by close geometric overlap on a fixed subset
                    scores = [geometry(coarse_se, coarse_te, m, ct1, ct2) for m in candidates]
                    best = max(range(len(candidates)), key=lambda j: (scores[j]['overlap_0.03'], -scores[j]['rmse']))
                    for label, matrix in [('feature_consensus', candidates[0]), ('geometric_consensus', candidates[best])]:
                        key = f'{reference}_{moving}_{voxel}_{k}_{method}_{seed}_{label}'
                        matrices[key] = matrix.tolist()
                        result = {**run_meta, 'method': label, **match_stats(source,target,correspondence,matrix), **geometry(se,te,matrix,stree,ttree)}
                        if moving == 'synthetic':
                            error = matrix @ np.linalg.inv(known)
                            result['rotation_error_deg'] = float(np.rad2deg(Rotation.from_matrix(error[:3,:3]).magnitude()))
                            result['translation_error'] = float(np.linalg.norm(error[:3,3]))
                            result['point_recovery_rmse'] = float(np.sqrt(np.mean(np.sum((transform(se,matrix)-transform(se,known))**2,axis=1))))
                        rows.append(result)
                    if (voxel,k)==CONFIGS[0] and seed==args.seed:
                        # save correspondence endpoints for spatial inspection without mesh recomputation
                        np.savez_compressed(output / f'{reference}_{moving}_{method}_matches.npz', source=source[correspondence[:,0]], target=target[correspondence[:,1]], transform=candidates[0], inliers=np.linalg.norm(transform(source[correspondence[:,0]],candidates[0])-target[correspondence[:,1]],axis=1)<=THRESHOLD)
                print(f'  {moving}->{reference} {method}: {len(correspondence)} matches', flush=True)
        write_csv(output/'alignment.csv', rows)
        write_csv(output/'matching.csv', match_rows)
        (output/'hypotheses.json').write_text(json.dumps(matrices, indent=2))
    (output/'config.json').write_text(json.dumps(vars(args), indent=2))


def main():
    from reefvision.geometry.dataset import REEFS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reef', nargs='+', choices=REEFS, default=['C1','C5'])
    parser.add_argument('--n-points', type=int, default=500000)
    parser.add_argument('--n-eval', type=int, default=100000)
    parser.add_argument('--iterations', type=int, default=20000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--baseline-only', action='store_true')
    args = parser.parse_args()
    if not 3000 <= args.n_eval <= args.n_points or args.iterations < 1:
        parser.error('Require 3000 <= n-eval <= n-points and positive iterations')
    for reef in args.reef:
        run(reef, args)


if __name__ == '__main__':
    main()
