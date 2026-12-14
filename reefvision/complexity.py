import numpy as np
from shapely import polygons, union_all


SCALES = (0.025, 0.05, 0.1, 0.2, 0.4)


def triangle_geometry(vertices, triangles):
    """Return triangle areas and unit normals, excluding degenerate faces."""
    faces = vertices[triangles]
    cross = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    lengths = np.linalg.norm(cross, axis=1)
    valid = lengths > 0
    return faces[valid], lengths[valid] / 2, cross[valid] / lengths[valid, None]


def sample_surface(faces, areas, n_points=1_000_000, seed=42):
    """Sample uniformly with respect to surface area."""
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(faces), n_points, p=areas / areas.sum())
    u, v = rng.random((2, n_points))
    r = np.sqrt(u)
    selected = faces[indices]
    return (1-r)[:, None] * selected[:, 0] + (r*(1-v))[:, None] * selected[:, 1] + (r*v)[:, None] * selected[:, 2]


def normal_dispersion(areas, normals):
    """Measure area-weighted axial orientation dispersion."""
    tensor = (normals.T * areas) @ normals / areas.sum()
    eigenvalues = np.linalg.eigvalsh(tensor)
    return float(np.clip(1.5 * (1 - eigenvalues[-1]), 0, 1))


def projected_area(faces, batch_size=10000):
    """Compute the union area of triangles projected onto the XY plane."""
    pieces = []
    for start in range(0, len(faces), batch_size):
        xy = faces[start:start + batch_size, :, :2]
        a, b = xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
        valid = np.abs(a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]) > 0
        if valid.any():
            pieces.append(union_all(polygons(xy[valid])))
    return float(union_all(pieces).area)


def occupancy_metrics(points, lower, upper, scales=SCALES):
    """Compute fixed-grid sample occupancy and mass lacunarity, including empty boxes."""
    rows = []
    for scale in scales:
        shape = np.maximum(1, np.ceil((upper - lower) / scale).astype(int))
        indices = np.floor((points - lower) / scale).astype(int)
        indices = np.clip(indices, 0, shape - 1)
        keys = np.ravel_multi_index(indices.T, tuple(shape))
        _, counts = np.unique(keys, return_counts=True)
        total = int(np.prod(shape))
        mass = counts.astype(float)
        lacunarity = total * np.sum(mass**2) / np.sum(mass)**2
        rows.append(dict(scale=float(scale), occupied_boxes=len(counts), total_boxes=total, lacunarity=float(lacunarity)))
    return rows


def fractal_dimension(rows):
    """Fit an effective box-counting dimension over the specified finite scales."""
    x = np.log(1 / np.array([row['scale'] for row in rows]))
    y = np.log([row['occupied_boxes'] for row in rows])
    slope, intercept = np.polyfit(x, y, 1)
    residual = np.sum((y - (slope*x + intercept))**2)
    total = np.sum((y - y.mean())**2)
    return float(slope), float(1 - residual / total) if total > 0 else float('nan')


def measure_complexity(vertices, triangles, lower, upper, n_points=1_000_000, seed=42):
    """Measure surface complexity using a shared spatial domain."""
    faces, areas, normals = triangle_geometry(vertices, triangles)
    if not len(areas):
        raise ValueError('Mesh has no positive-area triangles')
    points = sample_surface(faces, areas, n_points, seed)
    rows = occupancy_metrics(points, lower, upper)
    dimension, r2 = fractal_dimension(rows)
    footprint = projected_area(faces)
    if footprint <= 0:
        raise ValueError('Projected area is zero')
    metrics = dict(fractal_dimension=dimension, fractal_r2=r2, rugosity=float(areas.sum()/footprint), normal_dispersion=normal_dispersion(areas, normals), n_points=n_points, seed=seed)
    return metrics, rows
