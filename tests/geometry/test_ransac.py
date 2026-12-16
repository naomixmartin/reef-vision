import time
import numpy as np
from scipy.spatial.transform import Rotation
from reefvision.geometry.registration import estimate_rigid_transform, transform_points
from reefvision.geometry.ransac import ransac_registration


def test_ransac(outlier_ratio: float):
    """Validate transformation recovery in the presence of incorrect correspondences."""

    rng = np.random.default_rng(42)
    n_points = 1000

    # generate source and ground-truth target
    source = rng.uniform(-1, 1, size=(n_points, 3))
    R_true = Rotation.from_euler("xyz", [30, 45, 60], degrees=True).as_matrix()
    t_true = np.array([2.0, -3.0, 5.0])
    target_true = transform_points(source, R_true, t_true)

    # add measurement noise
    target = target_true + rng.normal(0, 0.002, size=target_true.shape)

    # introduce incorrect correspondences
    n_outliers = int(n_points * outlier_ratio)
    outlier_indices = rng.choice(n_points, size=n_outliers, replace=False)
    incorrect_indices = (outlier_indices + rng.integers(1, n_points, size=n_outliers)) % n_points
    target[outlier_indices] = target_true[incorrect_indices]

    true_inliers = np.ones(n_points, dtype=bool)
    true_inliers[outlier_indices] = False

    # estimate transformation without ransac
    R_direct, t_direct = estimate_rigid_transform(source, target)
    direct_recovered = transform_points(source, R_direct, t_direct)
    direct_rmse = np.sqrt(np.mean(np.sum((direct_recovered - target_true) ** 2, axis=1)))

    # estimate transformation using ransac
    start = time.perf_counter()
    result = ransac_registration(source, target, threshold=0.02)
    elapsed = time.perf_counter() - start

    R_est, t_est = result["R"], result["t"]
    recovered = transform_points(source, R_est, t_est)

    # calculate transformation errors
    rotation_error = np.degrees(Rotation.from_matrix(R_est @ R_true.T).magnitude())
    translation_error = np.linalg.norm(t_est - t_true)
    recovery_rmse = np.sqrt(np.mean(np.sum((recovered - target_true) ** 2, axis=1)))

    # evaluate inlier classification
    true_positives = np.count_nonzero(result["inliers"] & true_inliers)
    precision = true_positives / result["inlier_count"]
    recall = true_positives / np.count_nonzero(true_inliers)

    print(f"\nOutlier ratio: {outlier_ratio:.0%}")
    print(f"Expected inlier ratio: {1 - outlier_ratio:.2%}")
    print(f"Estimated inlier ratio: {result['inlier_ratio']:.2%}")
    print(f"Iterations: {result['iterations']}")
    print(f"Valid samples: {result['valid_samples']}")
    print(f"Rotation error: {rotation_error:.8f} degrees")
    print(f"Translation error: {translation_error:.8f}")
    print(f"Direct estimation RMSE: {direct_rmse:.8f}")
    print(f"RANSAC recovery RMSE: {recovery_rmse:.8f}")
    print(f"Inlier RMSE: {result['rmse']:.8f}")
    print(f"Inlier precision: {precision:.2%}")
    print(f"Inlier recall: {recall:.2%}")
    print(f"Runtime: {elapsed:.4f} seconds")

    assert rotation_error < 0.5
    assert translation_error < 0.01
    assert recovery_rmse < 0.01
    assert precision > 0.95
    assert recall > 0.95


def main():
    for outlier_ratio in [0.0, 0.2, 0.5, 0.8, 0.9]:
        test_ransac(outlier_ratio)

    print("\nAll RANSAC checks passed.")


if __name__ == "__main__":
    main()