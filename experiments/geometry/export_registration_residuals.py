"""Export final registration residuals without rerunning registration."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from experiments.geometry.review_alignment import load_mesh_arrays, transform, residuals, metrics, save_visuals, write_csv
from reefvision.geometry.dataset import REEFS, mesh_paths
from reefvision.geometry.preprocessing import sample_surface

ROOT = Path(__file__).resolve().parents[2]


def export_residuals(reef, n_eval=100_000):
    """Save final ICP residual figures and directional evaluation metrics."""
    paths = mesh_paths(reef)
    registered = ROOT / 'data/processed' / reef / 'registered/reference_2019'
    output = ROOT / 'outputs/experiments/final_registration' / reef
    output.mkdir(parents=True, exist_ok=True)
    target = sample_surface(*load_mesh_arrays(paths[2019])[:2], n_eval, 10042 + 2019)
    target_tree = cKDTree(target)
    bounds = np.quantile(target[:, 2], [1/3, 2/3])
    rows = []
    for year in (2020, 2022):
        source = sample_surface(*load_mesh_arrays(paths[year])[:2], n_eval, 10042 + year)
        source_tree = cKDTree(source)
        saved = json.loads((registered / f'{reef}_{year}_to_2019_registration.json').read_text())
        T = np.asarray(saved['T_final'])
        aligned = transform(source, T)
        f, b = residuals(source, target, source_tree, target_tree, T)
        sm, tm = np.digitize(aligned[:, 2], bounds), np.digitize(target[:, 2], bounds)
        for region, index in [('all', None), ('lower', 0), ('middle', 1), ('upper', 2)]:
            d1, d2 = (f, b) if index is None else (f[sm == index], b[tm == index])
            for direction, d in [('moving_to_reference', d1), ('reference_to_moving', d2), ('pooled', np.r_[d1, d2])]:
                rows.append(dict(reef=reef, moving=year, method='production_icp', region=region, direction=direction, **metrics(d)))
        folder = output / 'figures'
        folder.mkdir(exist_ok=True)
        save_visuals(folder, source, target, f, b, T, aligned, save_clouds=False, filename=f'{year}_to_2019_residuals.png')
        write_csv(output / 'surface_metrics.csv', rows)
        print(f'{reef} {year}: overlap@0.02={metrics(np.r_[f,b])["overlap_0.02"]:.2%}', flush=True)
    (output / 'config.json').write_text(json.dumps(dict(reef=reef, n_eval=n_eval, seed_base=10042, geometry='registered_full', reference_z_quantiles=bounds.tolist(), method='production_icp', metric='bidirectional nearest-neighbor point distances'), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reef', choices=REEFS, default='C5')
    parser.add_argument('--n-eval', type=int, default=100000)
    args = parser.parse_args()
    if args.n_eval < 100:
        parser.error('Require at least 100 evaluation points')
    export_residuals(args.reef, args.n_eval)


if __name__ == '__main__':
    main()
