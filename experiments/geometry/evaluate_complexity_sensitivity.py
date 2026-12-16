from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from reefvision.geometry.io import load_mesh
from reefvision.geometry.complexity import triangle_geometry, sample_surface, occupancy_metrics, fractal_dimension, measure_complexity
from reefvision.geometry.dataset import ROOT, YEARS


def main():
    """Check resolution and grid sensitivity on C5 without rerunning registration."""
    source = ROOT / 'data/processed/C5/isolated/reference_2019'
    output = ROOT / 'outputs/experiments/complexity_sensitivity'
    output.mkdir(parents=True, exist_ok=True)
    meshes = [load_mesh(source / f'C5_{year}_to_2019_reef.ply') for year in YEARS]
    lower = np.floor(np.min([m.get_min_bound() for m in meshes], axis=0)/.4)*.4
    upper = np.ceil(np.max([m.get_max_bound() for m in meshes], axis=0)/.4)*.4
    original = meshes[0]
    count = len(original.triangles)
    targets = sorted({count, min(count, len(meshes[1].triangles)), max(1, count//2)}, reverse=True)
    resolution, multiscale, grid = [], [], []
    for target in targets:
        mesh = original if target == count else original.simplify_quadric_decimation(target)
        metrics, rows = measure_complexity(np.asarray(mesh.vertices), np.asarray(mesh.triangles), lower, upper)
        metrics.update(target_triangles=target, triangles=len(mesh.triangles))
        resolution.append(metrics)
        multiscale.extend(dict(row, triangles=len(mesh.triangles)) for row in rows)
        print(metrics, flush=True)
    # use equal-sized padded domains so shifts do not clip any samples
    for year, mesh in zip(YEARS, meshes):
        faces, areas, _ = triangle_geometry(np.asarray(mesh.vertices), np.asarray(mesh.triangles))
        points = sample_surface(faces, areas)
        for fraction in (0, .5):
            rows = []
            for scale in (.025, .05, .1, .2, .4):
                offset = fraction * scale
                rows.extend(occupancy_metrics(points, lower-.4+offset, upper+.4+offset, [scale]))
            dimension, r2 = fractal_dimension(rows)
            grid.extend(dict(row, year=year, shift_fraction=fraction, fractal_dimension=dimension, fractal_r2=r2) for row in rows)
    resolution = pd.DataFrame(resolution)
    multiscale = pd.DataFrame(multiscale)
    grid = pd.DataFrame(grid)
    resolution.to_csv(output / 'resolution_summary.csv', index=False)
    multiscale.to_csv(output / 'resolution_multiscale.csv', index=False)
    grid.to_csv(output / 'grid_sensitivity.csv', index=False)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, key in zip(axes, ('fractal_dimension', 'rugosity', 'normal_dispersion')):
        ax.plot(resolution.triangles, resolution[key], marker='o')
        ax.set(xlabel='Triangles', title=key.replace('_', ' ').title())
    fig.tight_layout()
    fig.savefig(output / 'resolution_sensitivity.png', dpi=250)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    for (year, shift), group in grid.groupby(['year', 'shift_fraction']):
        ax.plot(group.scale, group.lacunarity, marker='o', label=f'{year}, shift {shift:g}')
    ax.set(xscale='log', xlabel='Box size', ylabel='Lacunarity')
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / 'grid_sensitivity.png', dpi=250)
    plt.close(fig)


if __name__ == '__main__':
    main()
