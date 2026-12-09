from pathlib import Path
import open3d as o3d
import numpy as np


def load_mesh(path: str | Path) -> o3d.geometry.TriangleMesh:
    """Load a triangle mesh from disk."""
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    mesh = o3d.io.read_triangle_mesh(str(path))

    if not mesh.has_vertices() or not mesh.has_triangles():
        raise ValueError(f"Invalid triangle mesh: {path}")

    return mesh

def save_point_cloud(path: str | Path, data: dict):
    """Save a processed point cloud and its associated attributes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)


def load_point_cloud(path: str | Path) -> dict:
    """Load a processed point cloud and its associated attributes."""
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}