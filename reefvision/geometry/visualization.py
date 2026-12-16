import open3d as o3d


def visualize_meshes(meshes: list, title: str = "ReefVision") -> None:
    """Display meshes in an interactive 3D viewer."""
    geometries = list(meshes)
    axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.25)
    geometries.append(axes)

    o3d.visualization.draw_geometries(
        geometries,
        window_name=title,
        width=1200,
        height=800,
        mesh_show_back_face=True,
    )
