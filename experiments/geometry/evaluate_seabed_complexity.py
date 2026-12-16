"""Compare production complexity metrics across seabed preprocessing choices."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from reefvision.geometry.complexity import measure_complexity, SCALES
from reefvision.geometry.dataset import REEFS
from experiments.geometry.evaluate_seabed_quantification import load_mesh, largest_component

ROOT = Path(__file__).resolve().parents[2]
YEARS = (2019, 2020, 2022)
MODES = ('full', 'largest_only', 'production')
METRICS = ('fractal_dimension', 'rugosity', 'normal_dispersion')
LABELS = ('Effective fractal dimension', 'Rugosity', 'Normal dispersion')


def mesh_path(reef, year, mode):
    """Resolve the same input geometry as the structural change ablation."""
    root = ROOT / 'data/processed' / reef
    prefix = f'{reef}_{year}_to_2019'
    if mode == 'production':
        return root / 'isolated/reference_2019' / f'{prefix}_reef.ply'
    return root / 'registered/reference_2019' / f'{prefix}.ply'


def shared_bounds(reef):
    """Determine one grid domain encompassing every survey and geometry mode."""
    bounds = []
    for year in YEARS:
        for mode in ('full', 'production'):
            mesh = load_mesh(mesh_path(reef, year, mode))
            bounds.append((mesh.get_min_bound(), mesh.get_max_bound()))
            del mesh
    step = max(SCALES)
    lower = np.floor(np.min([b[0] for b in bounds], axis=0) / step) * step
    upper = np.ceil(np.max([b[1] for b in bounds], axis=0) / step) * step
    return lower, np.maximum(upper, lower + step)


def save_tables(output, summary, scales):
    """Persist completed evaluations and temporal percentage changes."""
    frame = pd.DataFrame(summary)
    multi = pd.DataFrame(scales)
    frame.to_csv(output / 'complexity_summary.csv', index=False)
    multi.to_csv(output / 'multiscale_complexity.csv', index=False)
    rows = []
    for mode, group in frame.groupby('geometry'):
        group = group.set_index('year')
        for before, after in ((2019, 2020), (2020, 2022), (2019, 2022)):
            if before not in group.index or after not in group.index:
                continue
            for metric in METRICS:
                a, b = group.loc[before, metric], group.loc[after, metric]
                rows.append(dict(reef=group.loc[before, 'reef'], geometry=mode, before=before, after=after, metric=metric, before_value=a, after_value=b, change=b-a, change_pct=100*(b-a)/a if a else np.nan))
    for (mode, scale), group in multi.groupby(['geometry', 'scale']):
        group = group.set_index('year')
        for before, after in ((2019, 2020), (2020, 2022), (2019, 2022)):
            if before in group.index and after in group.index:
                a, b = group.loc[before, 'lacunarity'], group.loc[after, 'lacunarity']
                rows.append(dict(reef=group.loc[before, 'reef'], geometry=mode, before=before, after=after, metric=f'lacunarity_{scale:g}', before_value=a, after_value=b, change=b-a, change_pct=100*(b-a)/a))
    pd.DataFrame(rows, columns=['reef', 'geometry', 'before', 'after', 'metric', 'before_value', 'after_value', 'change', 'change_pct']).to_csv(output / 'temporal_changes.csv', index=False)


def plot_comparison(summary, scales, output, reef):
    """Plot absolute and normalized trajectories and scale-dependent lacunarity."""
    frame, multi = pd.DataFrame(summary), pd.DataFrame(scales)
    for normalized in (False, True):
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
        for ax, key, label in zip(axes, METRICS, LABELS):
            for mode in MODES:
                g = frame[frame.geometry == mode].sort_values('year')
                values = g[key] if not normalized else 100 * g[key] / g[key].iloc[0]
                ax.plot(g.year, values, marker='o', label=mode)
            ax.set(title=label, xticks=YEARS)
            if normalized:
                ax.axhline(100, color='gray', linestyle='--', linewidth=.8)
                ax.set_ylabel('% of own 2019 baseline')
            ax.grid(alpha=.2)
        axes[0].legend()
        fig.suptitle(f'{reef}: complexity sensitivity to seabed removal')
        fig.tight_layout()
        fig.savefig(output / ('normalized_complexity.png' if normalized else 'temporal_complexity.png'), dpi=200)
        plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for col, year in enumerate(YEARS):
        for mode in MODES:
            g = multi[(multi.year == year) & (multi.geometry == mode)].sort_values('scale')
            axes[0, col].loglog(1/g.scale, g.occupied_boxes, marker='o', label=mode)
            axes[1, col].loglog(g.scale, g.lacunarity, marker='o', label=mode)
        axes[0, col].set(title=str(year), xlabel='Inverse box size', ylabel='Occupied boxes')
        axes[1, col].set(xlabel='Box size', ylabel='Lacunarity')
    axes[0, 0].legend()
    fig.suptitle(f'{reef}: multiscale comparison on a shared grid')
    fig.tight_layout()
    fig.savefig(output / 'multiscale_complexity.png', dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reef', nargs='+', choices=REEFS, default=['C1'])
    parser.add_argument('--n-points', type=int, default=1_000_000)
    args = parser.parse_args()
    if args.n_points < 1:
        parser.error('Sample count must be positive')
    for reef in args.reef:
        output = ROOT / 'outputs/experiments/seabed_complexity' / reef
        output.mkdir(parents=True, exist_ok=True)
        lower, upper = shared_bounds(reef)
        (output / 'config.json').write_text(json.dumps(dict(reef=reef, n_points=args.n_points, seed=42, scales=list(SCALES), lower=lower.tolist(), upper=upper.tolist()), indent=2))
        summary, scales = [], []
        for mode in MODES:
            for year in YEARS:
                print(f'{reef} {mode} {year}: evaluating', flush=True)
                start = perf_counter()
                path = mesh_path(reef, year, mode)
                mesh = load_mesh(path)
                if mode == 'largest_only':
                    mesh = largest_component(mesh)
                metadata = path.with_name(path.name.replace('_reef.ply', '_isolation.json'))
                actual_geometry = json.loads(metadata.read_text()).get('geometry', 'unknown') if mode == 'production' and metadata.exists() else ('unknown' if mode == 'production' else mode)
                metrics, rows = measure_complexity(np.asarray(mesh.vertices), np.asarray(mesh.triangles), lower, upper, n_points=args.n_points, seed=42)
                metrics.update(reef=reef, year=year, geometry=mode, actual_geometry=actual_geometry, surface_area=mesh.get_surface_area(), runtime=perf_counter()-start)
                summary.append(metrics)
                scales.extend(dict(row, reef=reef, year=year, geometry=mode) for row in rows)
                save_tables(output, summary, scales)
                print(f'  FD={metrics["fractal_dimension"]:.6f}, rugosity={metrics["rugosity"]:.6f}, dispersion={metrics["normal_dispersion"]:.6f}, runtime={metrics["runtime"]:.1f}s', flush=True)
                del mesh
        plot_comparison(summary, scales, output, reef)
        print(f'Saved: {output}', flush=True)


if __name__ == '__main__':
    main()
