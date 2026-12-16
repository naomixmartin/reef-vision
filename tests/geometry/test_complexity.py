import numpy as np
from reefvision.geometry.complexity import triangle_geometry, projected_area, normal_dispersion, occupancy_metrics, fractal_dimension


def main():
    """Check analytical geometry and occupancy cases."""
    vertices = np.array([[0.,0,0], [1,0,0], [1,1,0], [0,1,0]])
    faces, areas, normals = triangle_geometry(vertices, np.array([[0,1,2], [0,2,3]]))
    assert np.isclose(areas.sum()/projected_area(faces), 1)
    assert np.isclose(projected_area(np.concatenate([faces, faces + [0,0,1]])), 1)
    assert np.isclose(normal_dispersion(areas, normals), 0)
    assert np.isclose(normal_dispersion(np.ones(3), np.eye(3)), 1)
    assert np.isclose(normal_dispersion(areas, -normals), 0)
    x, y = np.meshgrid((np.arange(128)+.5)/128, (np.arange(128)+.5)/128)
    points = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    rows = occupancy_metrics(points, np.zeros(3), np.array([1,1,0]), [.0625,.125,.25,.5])
    d, r2 = fractal_dimension(rows)
    assert np.isclose(d, 2) and np.isclose(r2, 1)
    assert all(np.isclose(row['lacunarity'], 1) for row in rows)
    rows = occupancy_metrics(points, np.zeros(3), np.ones(3), [.5])
    assert np.isclose(rows[0]['lacunarity'], 2)
    print('All complexity checks passed.')


if __name__ == '__main__':
    main()
