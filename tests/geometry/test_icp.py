import numpy as np
from scipy.spatial.transform import Rotation

from reefvision.geometry.icp import icp_registration
from reefvision.geometry.registration import transform_points


def main():
    rng = np.random.default_rng(42)

    # generate an ellipsoid with analytical surface normals
    directions = rng.normal(size=(10_000, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)

    axes = np.array([1.0, 0.7, 0.4])
    target = directions * axes

    target_normals = target / axes ** 2
    target_normals /= np.linalg.norm(target_normals, axis=1, keepdims=True)

    # apply a known rigid transformation
    R_forward = Rotation.from_euler("xyz", [5, 4, 3], degrees=True).as_matrix()
    t_forward = np.array([0.05, -0.03, 0.02])

    source = transform_points(target, R_forward, t_forward)
    source_normals = target_normals @ R_forward.T

    # calculate the exact inverse transformation
    R_true = R_forward.T
    t_true = -R_true @ t_forward

    configurations = [
        ("point_to_point", None),
        ("point_to_plane", None),
        ("point_to_plane", 45)
    ]

    for method, normal_angle in configurations:

        result = icp_registration(
            source, target,
            source_normals=source_normals,
            target_normals=target_normals,
            method=method,
            max_distance=0.15,
            max_normal_angle=normal_angle,
            max_iterations=100
        )

        # evaluate against exact ground truth
        recovered = transform_points(source, result["R"], result["t"])
        errors = np.linalg.norm(recovered - target, axis=1)

        rotation_error = np.rad2deg(Rotation.from_matrix(result["R"] @ R_true.T).magnitude())
        translation_error = np.linalg.norm(result["t"] - t_true)
        point_rmse = np.sqrt(np.mean(errors ** 2))

        print(f"\nMethod: {method}")
        print(f"Normal rejection: {normal_angle}")
        print(f"Converged: {result['converged']}")
        print(f"Iterations: {result['iterations']}")
        print(f"Fitness: {result['fitness'] * 100:.2f}%")
        print(f"Correspondence RMSE: {result['rmse']:.8f}")
        print(f"Rotation error: {rotation_error:.8f} degrees")
        print(f"Translation error: {translation_error:.8f}")
        print(f"Point recovery RMSE: {point_rmse:.8f}")

        assert np.allclose(result["R"].T @ result["R"], np.eye(3))
        assert np.isclose(np.linalg.det(result["R"]), 1)
        assert rotation_error < 0.01
        assert translation_error < 1e-4
        assert point_rmse < 1e-4

    print("\nAll ICP tests passed")


if __name__ == "__main__":
    main()