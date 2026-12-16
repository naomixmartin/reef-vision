"""Review temporal registration using spatial residuals and manually paired landmarks."""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
THRESHOLDS = (0.02, 0.03, 0.05)


def transform(points, T):
    """Apply a moving-to-reference rigid transformation."""
    return points @ T[:3, :3].T + T[:3, 3]


def residuals(source, target, source_tree, target_tree, T):
    """Calculate bidirectional nearest-neighbor distances in the common frame."""
    return target_tree.query(transform(source, T), workers=-1)[0], source_tree.query((target - T[:3, 3]) @ T[:3, :3], workers=-1)[0]


def metrics(d):
    """Summarize distances using fixed thresholds."""
    result = {'count': len(d), 'rmse': None, 'median': None, 'p95': None}
    if len(d):
        result.update(rmse=float(np.sqrt(np.mean(d**2))), median=float(np.median(d)), p95=float(np.quantile(d, .95)))
    for threshold in THRESHOLDS:
        keep = d <= threshold
        result[f'overlap_{threshold}'] = float(keep.mean()) if len(d) else None
        result[f'gated_rmse_{threshold}'] = float(np.sqrt(np.mean(d[keep]**2))) if keep.any() else None
    return result


def write_csv(path, rows):
    """Save an experiment table."""
    if rows:
        with path.open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)


def make_cloud(points, colors):
    """Create a colored Open3D point cloud."""
    import open3d as o3d
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points)
    cloud.colors = o3d.utility.Vector3dVector(np.broadcast_to(colors, points.shape).copy())
    return cloud


def pick(points, title):
    """Select ordered points in an interactive Open3D window."""
    import open3d as o3d
    print(f'\n{title}: Shift+left click to select; Shift+right click to undo; Q to finish.', flush=True)
    vis = o3d.visualization.VisualizerWithEditing()
    if not vis.create_window(window_name=title, width=1200, height=800):
        raise RuntimeError('Unable to open Open3D landmark selection window')
    try:
        vis.add_geometry(make_cloud(points, [0.55, 0.68, 0.75]))
        vis.get_render_option().point_size = 3
        vis.run()
        indices = np.asarray(vis.get_picked_points(), dtype=int)
    finally:
        vis.destroy_window()
    return indices


def load_mesh_arrays(path):
    """Load original mesh geometry using production I/O."""
    from reefvision.geometry.io import load_mesh
    mesh = load_mesh(path)
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    return np.asarray(mesh.vertices).copy(), np.asarray(mesh.triangles).copy(), np.asarray(mesh.vertex_normals).copy()


def manual_pose(source, target, n_fit):
    """Fit the production rigid solver to the designated fitting landmarks."""
    from reefvision.geometry.registration import estimate_rigid_transform
    for points in (source[:n_fit], target[:n_fit]):
        if np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
            raise ValueError('Fitting landmarks must not be collinear')
    R, t = estimate_rigid_transform(source[:n_fit], target[:n_fit])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def refine(source, target, T):
    """Refine manual initialization using unchanged production ICP settings."""
    from reefvision.geometry import registration_pipeline as p
    from reefvision.geometry.preprocessing import preprocess_mesh
    clouds = [preprocess_mesh(*a, p.N_POINTS, p.FINE_VOXEL, p.FINE_NORMAL_K, p.SEED) for a in (source, target)]
    s, t = clouds
    result = p.icp_registration(s['points'], t['points'], R_init=T[:3, :3], t_init=T[:3, 3], source_normals=s['normals'], target_normals=t['normals'], method='point_to_plane', max_distance=p.ICP_DISTANCE, max_normal_angle=p.ICP_NORMAL_ANGLE, max_iterations=p.ICP_ITERATIONS, rotation_tolerance=p.ROTATION_TOLERANCE, translation_tolerance=p.TRANSLATION_TOLERANCE)
    return p.make_transform(result['R'], result['t']), {k: result[k] for k in ('converged', 'fitness', 'rmse', 'iterations', 'stop_reason')}


def save_visuals(output, source, target, forward, backward, T, view, save_clouds=True, filename="residuals.png"):
    """Export distance-colored point clouds and comparable orthographic plots."""
    import open3d as o3d
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    norm = Normalize(vmin=0, vmax=.10, clip=True)
    cmap = plt.get_cmap('turbo')
    moved = transform(source, T)
    if save_clouds:
        for name, pts, d in [('moving', moved, forward), ('reference', target, backward)]:
            if not o3d.io.write_point_cloud(str(output / f'{name}_residuals.ply'), make_cloud(pts, cmap(norm(d))[:, :3])):
                raise RuntimeError('Point cloud export failed')
    # use shared bounds and the same projection for all poses in a pair
    combined = np.vstack((view, target))
    lo, hi = combined.min(axis=0), combined.max(axis=0)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    for row, (pts, d, label) in enumerate(((moved, forward, 'Later survey → 2019'), (target, backward, '2019 → later survey'))):
        for col, (x, y, depth, plane) in enumerate(((0, 1, 2, 'XY'), (0, 2, 1, 'XZ'))):
            ax = axes[row, col]
            order = np.argsort(pts[:, depth])
            ax.scatter(pts[order, x], pts[order, y], c=d[order], cmap=cmap, norm=norm, s=.65, linewidths=0, rasterized=True)
            ax.set(xlim=(lo[x]-.1, hi[x]+.1), ylim=(lo[y]-.1, hi[y]+.1), aspect='equal', title=f'{label} | {plane}', xlabel='XYZ'[x], ylabel='XYZ'[y])
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, label='Nearest-neighbor distance (coordinate units)', extend='max', shrink=.8)
    fig.savefig(output / filename, dpi=180)
    plt.close(fig)


def main():
    from reefvision.geometry.dataset import REEFS, mesh_paths
    from reefvision.geometry.preprocessing import sample_surface, voxel_downsample
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reef', choices=REEFS, default='C1')
    parser.add_argument('--years', nargs='+', type=int, choices=(2020, 2022), default=[2020, 2022])
    parser.add_argument('--pick', action='store_true', help='Select ordered matching landmarks in separate windows')
    parser.add_argument('--n-fit', type=int, default=4)
    parser.add_argument('--n-eval', type=int, default=100000)
    parser.add_argument('--refine', action='store_true', help='Run production ICP from manual initialization')
    parser.add_argument('--view', choices=('identity', 'production_ransac', 'production_icp', 'manual', 'manual_icp'), help='Display overlay for the requested pose')
    args = parser.parse_args()
    if args.n_fit < 3 or args.n_eval < 100:
        parser.error('Require at least three fitting landmarks and 100 evaluation points')
    base = ROOT / 'outputs/experiments/alignment_review' / args.reef
    output = base / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True)
    (output / 'config.json').write_text(json.dumps(vars(args), indent=2))
    paths = mesh_paths(args.reef)
    target_arrays = load_mesh_arrays(paths[2019])
    target = sample_surface(*target_arrays[:2], args.n_eval, 10042+2019)
    target_tree = cKDTree(target)
    bounds = np.quantile(target[:, 2], [1/3, 2/3])
    rows, landmark_rows, pose_rows = [], [], []
    for year in dict.fromkeys(args.years):
        print(f'\nReviewing {year} → 2019', flush=True)
        source_arrays = load_mesh_arrays(paths[year])
        source = sample_surface(*source_arrays[:2], args.n_eval, 10042+year)
        source_tree = cKDTree(source)
        saved_path = ROOT / 'data/processed' / args.reef / 'registered/reference_2019' / f'{args.reef}_{year}_to_2019_registration.json'
        saved = json.loads(saved_path.read_text())
        poses = {'identity': np.eye(4), 'production_ransac': np.asarray(saved['T_ransac']), 'production_icp': np.asarray(saved['T_final'])}
        auto = poses['production_icp']
        aligned = transform(source, auto)
        landmark_path = base / f'{year}_to_2019_landmarks.json'
        if args.pick:
            # pick in the original frames to avoid anchoring choices to the automatic pose
            a = voxel_downsample(sample_surface(*source_arrays[:2], 500000, 42), .005)
            b = voxel_downsample(sample_surface(*target_arrays[:2], 500000, 42), .005)
            print('Select 8–12 persistent, spatially distributed features. First fitting landmarks, then held-out landmarks. Use the same order in both windows.', flush=True)
            j = pick(b, f'2019 reference for {year}')
            i = pick(a, f'{year} moving survey — same landmark order')
            if len(i) != len(j) or len(i) < args.n_fit+2 or len(set(i)) != len(i) or len(set(j)) != len(j):
                raise ValueError('Select equal numbers of distinct landmarks, with at least two held out')
            manual_pose(a[i], b[j], args.n_fit)
            if landmark_path.exists():
                backup = output / f'{year}_previous_landmarks.json'
                backup.write_text(landmark_path.read_text())
            landmark_path.write_text(json.dumps({'moving': year, 'reference': 2019, 'n_fit': args.n_fit, 'source': a[i].tolist(), 'target': b[j].tolist()}, indent=2))
        landmarks = None
        if landmark_path.exists():
            landmarks = json.loads(landmark_path.read_text())
            (output / landmark_path.name).write_text(json.dumps(landmarks, indent=2))
            a, b, n_fit = np.asarray(landmarks['source']), np.asarray(landmarks['target']), landmarks['n_fit']
            poses['manual'] = manual_pose(a, b, n_fit)
            if args.refine:
                poses['manual_icp'], info = refine(source_arrays, target_arrays, poses['manual'])
                (output / f'{year}_manual_icp.json').write_text(json.dumps(info, indent=2, default=lambda x: x.item()))
        elif args.refine:
            print('No saved landmarks; skipping manual ICP. Run with --pick first.')
        # hold stratum membership fixed under all candidate transforms
        masks = [np.digitize(p[:, 2], bounds) for p in (aligned, target)]
        for label, T in poses.items():
            folder = output / str(year) / label
            folder.mkdir(parents=True)
            np.save(folder / 'transform.npy', T)
            f, bwd = residuals(source, target, source_tree, target_tree, T)
            for region, index in [('all', None), ('lower', 0), ('middle', 1), ('upper', 2)]:
                d1, d2 = (f, bwd) if index is None else (f[masks[0]==index], bwd[masks[1]==index])
                for direction, d in [('moving_to_reference', d1), ('reference_to_moving', d2), ('pooled', np.concatenate((d1, d2)))]:
                    rows.append({'moving': year, 'method': label, 'region': region, 'direction': direction, **metrics(d)})
            delta = T @ np.linalg.inv(auto)
            pose_rows.append({'moving': year, 'method': label, 'rotation_difference_deg': float(Rotation.from_matrix(delta[:3, :3]).magnitude()*180/np.pi), 'translation_difference': float(np.linalg.norm(delta[:3, 3])), 'point_displacement_rmse': float(np.sqrt(np.mean(np.sum((transform(source, T)-aligned)**2, axis=1))))})
            if landmarks is not None:
                errors = np.linalg.norm(transform(a, T)-b, axis=1)
                for k, error in enumerate(errors):
                    landmark_rows.append({'moving': year, 'method': label, 'landmark': k+1, 'split': 'fit' if k<n_fit else 'held_out', 'error': float(error)})
                print(f'  {label}: held-out landmark RMSE={np.sqrt(np.mean(errors[n_fit:]**2)):.6f}', flush=True)
            save_visuals(folder, source, target, f, bwd, T, aligned)
            write_csv(output / 'surface_metrics.csv', rows)
            write_csv(output / 'pose_comparison.csv', pose_rows)
            write_csv(output / 'landmark_errors.csv', landmark_rows)
            print(f'  {label}: overlap@0.02={metrics(np.r_[f,bwd])["overlap_0.02"]:.2%}', flush=True)
        if args.view:
            import open3d as o3d
            if args.view not in poses:
                print(f'Pose {args.view} unavailable; skipping overlay')
            else:
                o3d.visualization.draw_geometries([make_cloud(target, [0.2, .5, .9]), make_cloud(transform(source, poses[args.view]), [.9, .3, .2])], window_name=f'{year} / 2019: {args.view}', width=1200, height=800)
    (output / 'height_bins.json').write_text(json.dumps({'reference_z_quantiles': bounds.tolist(), 'moving_membership_pose': 'production_icp'}, indent=2))
    print(f'\nResults: {output}', flush=True)


if __name__ == '__main__':
    main()
