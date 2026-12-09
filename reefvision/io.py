from pathlib import Path
import open3d as o3d


def load_mesh(path: str | Path) -> o3d.geometry.TriangleMesh:
    """Load a triangle mesh from disk."""
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    mesh = o3d.io.read_triangle_mesh(str(path))

    if not mesh.has_vertices() or not mesh.has_triangles():
        raise ValueError(f"Invalid triangle mesh: {path}")

    return mesh
