"""Compare structural change estimates with and without seabed removal."""
import argparse
import copy
import csv
from pathlib import Path

import numpy as np
import open3d as o3d
from reefvision.geometry.preprocessing import sample_surface
from reefvision.geometry.dataset import REEFS

ROOT = Path(__file__).resolve().parents[2]
YEARS = (2019, 2020, 2022)
PAIRS = ((2019, 2020), (2020, 2022), (2019, 2022))


def load_mesh(path):
    """Load and validate a nonempty triangle mesh."""
    mesh = o3d.io.read_triangle_mesh(str(path))
    if not mesh.has_triangles() or mesh.get_surface_area() <= 0:
        raise ValueError(f"Missing or invalid mesh: {path}")
    return mesh


def largest_component(mesh):
    """Retain the connected triangle component with the largest surface area."""
    labels, _, areas = mesh.cluster_connected_triangles()
    result = copy.deepcopy(mesh)
    result.remove_triangles_by_mask(np.asarray(labels) != np.argmax(np.asarray(areas)))
    result.remove_unreferenced_vertices()
    return result


def prepare(mesh, count, seed):
    """Sample a surface and construct its triangle distance query scene."""
    points = sample_surface(np.asarray(mesh.vertices), np.asarray(mesh.triangles), count, seed)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return points, scene, mesh.get_surface_area()


def distances(points, scene):
    """Calculate unsigned point-to-triangle-mesh distances in batches."""
    return np.concatenate([scene.compute_distance(o3d.core.Tensor(points[i:i+50000].astype(np.float32))).numpy() for i in range(0, len(points), 50000)])


def write_rows(path, rows):
    """Save accumulated results after each completed comparison."""
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reef', nargs='+', choices=REEFS, default=['C1'])
    parser.add_argument('--n-points', type=int, default=500000)
    parser.add_argument('--threshold', type=float, default=0.02)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.n_points < 1 or args.threshold <= 0:
        parser.error('Require positive sample count and threshold')
    for reef in args.reef:
        root = ROOT / 'data/processed' / reef
        output = ROOT / 'outputs/experiments/seabed_quantification' / reef
        output.mkdir(parents=True, exist_ok=True)
        rows = []
        for mode in ('full', 'largest_only', 'production'):
            prepared = {}
            for year in YEARS:
                prefix = f'{reef}_{year}_to_2019'
                path = root / 'isolated/reference_2019' / f'{prefix}_reef.ply' if mode == 'production' else root / 'registered/reference_2019' / f'{prefix}.ply'
                mesh = load_mesh(path)
                if mode == 'largest_only':
                    mesh = largest_component(mesh)
                prepared[year] = prepare(mesh, args.n_points, args.seed + year)
                del mesh
            for before, after in PAIRS:
                a, sa, aa = prepared[before]
                b, sb, ab = prepared[after]
                forward, backward = distances(a, sb), distances(b, sa)
                loss, gain = float(np.mean(forward > args.threshold)), float(np.mean(backward > args.threshold))
                row = dict(reef=reef, geometry=mode, before=before, after=after, samples=args.n_points, threshold=args.threshold, before_area=aa, after_area=ab, net_area_change=ab-aa, net_area_change_pct=100*(ab-aa)/aa, unmatched_earlier_pct=100*loss, unmatched_later_pct=100*gain, unmatched_earlier_area=aa*loss, unmatched_later_area=ab*gain, symmetric_rmse=float(np.sqrt((np.mean(forward.astype(float)**2)+np.mean(backward.astype(float)**2))/2)))
                rows.append(row)
                write_rows(output / 'summary.csv', rows)
                print(f'{reef} {mode} {before}-{after}: area {aa:.3f} -> {ab:.3f}; unmatched earlier {100*loss:.2f}%, later {100*gain:.2f}%; RMSE {row["symmetric_rmse"]:.5f}', flush=True)
            del prepared
        print(f'Saved: {output / "summary.csv"}', flush=True)


if __name__ == '__main__':
    main()
