"""Select registered geometry for downstream reef analysis."""
import json
from pathlib import Path

import open3d as o3d
from reefvision.geometry.io import load_mesh

ROOT = Path(__file__).resolve().parents[2]
YEARS = (2019, 2020, 2022)


def add_geometry_flags(parser):
    """Expose independent optional geometry filters."""
    parser.add_argument('--segment-seabed', action='store_true', help='Remove estimated seabed (default: off).')
    parser.add_argument('--isolate-reef', action='store_true', help='Retain largest connected component (default: off).')


def geometry_name(segment=False, isolate=False):
    """Return the analysis geometry identifier."""
    return 'isolated_reef' if segment and isolate else 'segmented_reef' if segment else 'largest_only' if isolate else 'registered_full'


def geometry_paths(reef, segment=False, isolate=False, years=YEARS, registered=None, removal_threshold=.08, normal_angle=45, max_plane_angle=15, n_iterations=5000):
    """Resolve full meshes or prepare separately cached optional geometry."""
    registered = Path(registered) if registered is not None else ROOT / 'data/processed' / reef / 'registered/reference_2019'
    mode = geometry_name(segment, isolate)
    paths = {}
    for year in years:
        prefix = f'{reef}_{year}_to_2019'
        source = registered / f'{prefix}.ply'
        if not source.is_file():
            raise FileNotFoundError(source)
        if not segment and not isolate:
            paths[year] = source
            continue
        folder = registered.parent.parent / 'analysis_geometry' / mode / 'reference_2019'
        folder.mkdir(parents=True, exist_ok=True)
        destination = folder / f'{prefix}.ply'
        metadata = folder / f'{prefix}_geometry.json'
        stat = source.stat()
        settings = dict(geometry=mode, source=str(source.resolve()), source_size=stat.st_size, source_mtime_ns=stat.st_mtime_ns, removal_threshold=removal_threshold, normal_angle=normal_angle, max_plane_angle=max_plane_angle, n_iterations=n_iterations)
        if destination.is_file() and metadata.is_file() and json.loads(metadata.read_text()) == settings:
            paths[year] = destination
            continue
        from reefvision.geometry.seabed_segmentation import segment_seabed, isolate_reef
        mesh = load_mesh(source)
        # fail explicitly rather than silently mixing filtered and unfiltered surveys
        if segment:
            mesh = segment_seabed(mesh, removal_threshold=removal_threshold, normal_angle=normal_angle, max_angle=max_plane_angle, n_iterations=n_iterations)['reef']
        if isolate:
            mesh = isolate_reef(mesh)['reef']
        if not mesh.has_triangles() or mesh.get_surface_area() <= 0:
            raise ValueError(f'Empty analysis geometry: {reef} {year} {mode}')
        if not o3d.io.write_triangle_mesh(str(destination), mesh):
            raise RuntimeError(f'Failed to save {destination}')
        metadata.write_text(json.dumps(settings, indent=2))
        paths[year] = destination
    return paths
