from pathlib import Path
import numpy as np
from reefvision.geometry.io import load_mesh


def inspect_mesh(path: Path) -> None:
    """Inspect the geometric properties of a reef mesh."""
    mesh = load_mesh(path)
    vertices = np.asarray(mesh.vertices)
    normals = np.asarray(mesh.vertex_normals)

    minimum = vertices.min(axis=0)
    maximum = vertices.max(axis=0)
    extent = maximum - minimum
    centroid = vertices.mean(axis=0)

    print(f"\n=== {path.name} ===")
    print(f"Vertices: {len(vertices):,}")
    print(f"Triangles: {len(mesh.triangles):,}")
    print(f"Has normals: {mesh.has_vertex_normals()}")
    print(f"Has colors: {mesh.has_vertex_colors()}")
    print(f"Minimum bounds: {minimum}")
    print(f"Maximum bounds: {maximum}")
    print(f"Spatial extent: {extent}")
    print(f"Vertex centroid: {centroid}")
    print(f"Surface area: {mesh.get_surface_area():.4f}")

    if mesh.has_vertex_normals():
        lengths = np.linalg.norm(normals, axis=1)
        print(f"Mean normal length: {lengths.mean():.6f}")
        print(f"Normal length std: {lengths.std():.6f}")


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)

    for path in sorted(Path("data/raw/C5").glob("*.ply")):
        inspect_mesh(path)
