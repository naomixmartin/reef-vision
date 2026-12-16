import numpy as np
from scipy.spatial.transform import Rotation
from reefvision.geometry.registration import estimate_rigid_transform, transform_points


def test_transform(n_points: int):
    """Validate rigid transformation recovery using known correspondences."""

    rng = np.random.default_rng(42)

    # generate synthetic point cloud
    source = rng.uniform(-1, 1, size=(n_points, 3))

    # define ground-truth transformation
    R_true = Rotation.from_euler("xyz", [30, 45, 60], degrees=True).as_matrix()
    t_true = np.array([2.0, -3.0, 5.0])

    # transform source points
    target = transform_points(source, R_true, t_true)

    # estimate and apply transformation
    R_est, t_est = estimate_rigid_transform(source, target)
    recovered = transform_points(source, R_est, t_est)

    # calculate errors
    rotation_error = Rotation.from_matrix(R_est @ R_true.T).magnitude() * 180 / np.pi
    translation_error = np.linalg.norm(t_est - t_true)
    rmse = np.sqrt(np.mean(np.sum((recovered - target) ** 2, axis=1)))

    print(f"\nNumber of correspondences: {n_points}")
    print(f"Rotation error: {rotation_error:.10f} degrees")
    print(f"Translation error: {translation_error:.10f}")
    print(f"Recovery RMSE: {rmse:.10f}")
    print(f"Rotation determinant: {np.linalg.det(R_est):.10f}")

    assert np.allclose(R_est, R_true)
    assert np.allclose(t_est, t_true)
    assert np.allclose(R_est.T @ R_est, np.eye(3))
    assert np.isclose(np.linalg.det(R_est), 1)
    assert rmse < 1e-10


def test_degenerate():
    """Verify that collinear correspondences are rejected."""

    source = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
    target = source + np.array([1., 2., 3.])

    try:
        estimate_rigid_transform(source, target)
    except ValueError:
        print("\nDegenerate configuration correctly rejected.")
        return

    raise AssertionError("Degenerate configuration was not rejected")


def test_reflection():
    """Verify that estimated rotations cannot contain reflections."""

    rng = np.random.default_rng(42)
    source = rng.uniform(-1, 1, size=(100, 3))

    # reflect points across the yz plane
    target = source.copy()
    target[:, 0] *= -1

    R, t = estimate_rigid_transform(source, target)

    assert np.isclose(np.linalg.det(R), 1)
    assert np.allclose(R.T @ R, np.eye(3))

    print("\nReflection correction passed.")


def main():
    for n_points in [3, 10, 100, 1000]:
        test_transform(n_points)

    test_degenerate()
    test_reflection()

    print("\nAll registration checks passed.")


if __name__ == "__main__":
    main()