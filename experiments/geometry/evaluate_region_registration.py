"""Evaluate whether basal geometry biases production reef registration."""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from experiments.geometry.review_alignment import load_mesh_arrays, transform, residuals, metrics, write_csv, save_visuals
from reefvision.geometry import registration_pipeline as p
from reefvision.geometry.preprocessing import preprocess_mesh, sample_surface
from reefvision.geometry.dataset import REEFS, mesh_paths

ROOT = Path(__file__).resolve().parents[2]


def prepare(arrays):
    """Prepare full clouds using production parameters."""
    return {name: preprocess_mesh(*arrays, p.N_POINTS, voxel, k, p.SEED) for name, voxel, k in [('coarse', p.COARSE_VOXEL, p.COARSE_NORMAL_K), ('fine', p.FINE_VOXEL, p.FINE_NORMAL_K)]}


def subset(clouds, pose, cutoff):
    """Select points in a common reference-frame height band."""
    result = {}
    for name, cloud in clouds.items():
        keep = transform(cloud['points'], pose)[:, 2] >= cutoff
        result[name] = {key: value[keep] for key, value in cloud.items()}
    coarse = result['coarse']
    if len(coarse['points']) <= p.FEATURE_K or len(result['fine']['points']) < 3:
        raise ValueError('Insufficient points in selected region')
    result['features'] = p.extract_fpfh(coarse['points'], coarse['normals'], k=p.FEATURE_K, distance_power=p.DISTANCE_POWER)
    return result


def evaluate(rows, meta, source, target, trees, T, masks):
    """Evaluate full and fixed regional samples in both directions."""
    forward, backward = residuals(source, target, *trees, T)
    for region, sm, tm in masks:
        for direction, distances in [('moving_to_reference', forward[sm]), ('reference_to_moving', backward[tm]), ('symmetric', np.concatenate((forward[sm], backward[tm])))]:
            rows.append({**meta, 'region': region, 'direction': direction, **metrics(distances)})
    return forward, backward


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reef', choices=REEFS, default='C1')
    parser.add_argument('--years', nargs='+', type=int, choices=(2020, 2022), default=[2020, 2022])
    parser.add_argument('--n-eval', type=int, default=100000)
    parser.add_argument('--save-visuals', action='store_true')
    args = parser.parse_args()
    if args.n_eval < 100:
        parser.error('Require at least 100 evaluation points')
    output = ROOT / 'outputs/experiments/region_registration' / args.reef / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True)
    paths = mesh_paths(args.reef)
    arrays = load_mesh_arrays(paths[2019])
    target = sample_surface(*arrays[:2], args.n_eval, 10042+2019)
    bounds = np.quantile(target[:, 2], [1/3, 2/3])
    target_tree = cKDTree(target)
    clouds = prepare(arrays)
    del arrays
    configs = [('full', -np.inf), ('middle_upper', bounds[0]), ('upper', bounds[1])]
    (output / 'config.json').write_text(json.dumps({**vars(args), 'height_cutoffs': bounds.tolist(), 'selection_pose': 'saved production ICP', 'n_points': p.N_POINTS, 'coarse_voxel': p.COARSE_VOXEL, 'fine_voxel': p.FINE_VOXEL, 'feature_k': p.FEATURE_K, 'seed': p.SEED}, indent=2))
    rows, diagnostics = [], []
    for year in dict.fromkeys(args.years):
        arrays = load_mesh_arrays(paths[year])
        source = sample_surface(*arrays[:2], args.n_eval, 10042+year)
        source_clouds = prepare(arrays)
        del arrays
        saved = json.loads((ROOT / 'data/processed' / args.reef / 'registered/reference_2019' / f'{args.reef}_{year}_to_2019_registration.json').read_text())
        auto = np.asarray(saved['T_final'])
        z = transform(source, auto)[:, 2]
        tz = target[:, 2]
        masks = [('full', np.ones(len(z), bool), np.ones(len(tz), bool)), ('lower', z < bounds[0], tz < bounds[0]), ('middle', (z >= bounds[0]) & (z < bounds[1]), (tz >= bounds[0]) & (tz < bounds[1])), ('upper', z >= bounds[1], tz >= bounds[1])]
        trees = (cKDTree(source), target_tree)
        for name, cutoff in configs:
            print(f'{year} -> 2019: {name}', flush=True)
            try:
                s = subset(source_clouds, auto, cutoff)
                t = subset(clouds, np.eye(4), cutoff)
                result = p.register_clouds(s, t)
                meta = {'year': year, 'config': name, 'source_coarse': len(s['coarse']['points']), 'target_coarse': len(t['coarse']['points']), 'source_fine': len(s['fine']['points']), 'target_fine': len(t['fine']['points'])}
                diagnostics.append({**meta, 'ransac_success': result['ransac']['success'], 'ransac_inlier_ratio': result['ransac']['inlier_ratio'], 'icp_converged': result['icp']['converged'], 'icp_fitness': result['icp']['fitness'], 'icp_stop_reason': result['icp']['stop_reason']})
                for stage, T in [('ransac', result['T_ransac']), ('icp', result['T'])]:
                    folder = output / str(year) / name / stage
                    folder.mkdir(parents=True)
                    np.save(folder / 'transform.npy', T)
                    f, b = evaluate(rows, {'year': year, 'config': name, 'stage': stage}, source, target, trees, T, masks)
                    print(f'  {stage}: overlap@0.02={np.mean(np.concatenate((f,b)) <= .02):.2%}, RMSE={np.sqrt(np.mean(np.concatenate((f,b))**2)):.6f}', flush=True)
                    if args.save_visuals and stage == 'icp':
                        save_visuals(folder, source, target, f, b, T, transform(source, auto))
            except (ValueError, RuntimeError) as error:
                diagnostics.append({'year': year, 'config': name, 'error': str(error)})
                print(f'  Failed: {error}', flush=True)
            write_csv(output / 'surface_metrics.csv', rows)
            write_csv(output / 'registration_diagnostics.csv', diagnostics)
    print(f'Results: {output}')


if __name__ == '__main__':
    main()
