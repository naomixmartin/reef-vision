import argparse
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from reefvision.geometry.io import load_mesh
from reefvision.geometry.dataset import REEFS
from reefvision.geometry.analysis_geometry import add_geometry_flags, geometry_paths, geometry_name
from reefvision.geometry.complexity import measure_complexity


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / 'data/processed/C5/isolated/reference_2019'
OUTPUT = ROOT / 'outputs/experiments/complexity'
YEARS = [2019, 2020, 2022]


def plot_results(summary, scales, output=OUTPUT):
    """Save temporal metrics and multiscale curves."""
    plt.rcdefaults()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, key, label in zip(axes, ['fractal_dimension', 'rugosity', 'normal_dispersion'], ['Effective fractal dimension', 'Rugosity', 'Normal dispersion']):
        ax.plot(summary.year, summary[key], marker='o')
        ax.set_xticks(YEARS)
        ax.set_title(label)
        ax.grid(alpha=.2)
        for year, value in zip(summary.year, summary[key]):
            ax.annotate(f'{value:.3f}', (year, value), xytext=(0, 8), textcoords='offset points', ha='center')
        ax.margins(y=.25)
    fig.tight_layout()
    fig.savefig(output / 'temporal_complexity.png', dpi=250)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for year, group in scales.groupby('year'):
        axes[0].loglog(1/group.scale, group.occupied_boxes, marker='o', label=str(year))
        axes[1].loglog(group.scale, group.lacunarity, marker='o', label=str(year))
    axes[0].set(xlabel='Inverse box size', ylabel='Occupied boxes', title='Box counting')
    axes[1].set(xlabel='Box size', ylabel='Lacunarity', title='Multiscale lacunarity')
    from matplotlib.ticker import NullLocator, NullFormatter
    for ax, ticks in zip(axes, [sorted(1/scales.scale.unique()), sorted(scales.scale.unique())]):
        ax.set_xticks(ticks, [f'{x:g}' for x in ticks])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.legend()
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output / 'multiscale_complexity.png', dpi=250)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for key in ['fractal_dimension', 'rugosity', 'normal_dispersion']:
        ax.plot(summary.year, 100 * summary[key] / summary[key].iloc[0], marker='o', label=key.replace('_', ' ').title())
    ax.axhline(100, color='gray', linestyle='--')
    ax.set(xticks=YEARS, ylabel='Percentage of 2019 baseline', ylim=(0, None))
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / 'normalized_complexity.png', dpi=250)
    plt.close(fig)


def main():
    """Evaluate all three survey meshes using common scales and bounds."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--reef', choices=REEFS, default='C5')
    parser.add_argument('--plots-only', action='store_true')
    parser.add_argument('--n-points', type=int, default=1_000_000)
    add_geometry_flags(parser)
    args = parser.parse_args()
    if args.n_points <= 0:
        parser.error('Sample count must be positive')
    OUTPUT = ROOT / 'outputs/experiments/complexity' / args.reef
    if args.plots_only:
        plot_results(pd.read_csv(OUTPUT / 'complexity_summary.csv'), pd.read_csv(OUTPUT / 'multiscale_complexity.csv'), OUTPUT)
        return
    paths = geometry_paths(args.reef, args.segment_seabed, args.isolate_reef)
    bounds = []
    for year in YEARS:
        mesh = load_mesh(paths[year])
        bounds.append((mesh.get_min_bound(), mesh.get_max_bound()))
    lower = np.floor(np.min([b[0] for b in bounds], axis=0)/.4)*.4
    upper = np.ceil(np.max([b[1] for b in bounds], axis=0)/.4)*.4
    upper = np.maximum(upper, lower + .4)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary, scales = [], []
    for year in YEARS:
        print(f'Evaluating {year}', flush=True)
        start = perf_counter()
        mesh = load_mesh(paths[year])
        metrics, rows = measure_complexity(np.asarray(mesh.vertices), np.asarray(mesh.triangles), lower, upper, args.n_points)
        metrics.update(reef=args.reef, year=year, geometry=geometry_name(args.segment_seabed, args.isolate_reef), runtime=perf_counter()-start)
        summary.append(metrics)
        scales.extend(dict(row, reef=args.reef, year=year, geometry=geometry_name(args.segment_seabed, args.isolate_reef)) for row in rows)
        pd.DataFrame(summary).to_csv(OUTPUT / "complexity_summary.csv", index=False)
        pd.DataFrame(scales).to_csv(OUTPUT / "multiscale_complexity.csv", index=False)
        print(metrics, flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary, scales = pd.DataFrame(summary), pd.DataFrame(scales)
    summary.to_csv(OUTPUT / 'complexity_summary.csv', index=False)
    scales.to_csv(OUTPUT / 'multiscale_complexity.csv', index=False)
    pd.DataFrame([dict(zip(['xmin','ymin','zmin','xmax','ymax','zmax'], np.r_[lower, upper]))]).to_csv(OUTPUT / 'grid_bounds.csv', index=False)
    plot_results(summary, scales, OUTPUT)
    print(f'Results saved to {OUTPUT}')


if __name__ == '__main__':
    main()
