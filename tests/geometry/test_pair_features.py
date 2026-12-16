import numpy as np
from scipy.spatial.transform import Rotation

from reefvision.geometry.features import compute_pair_features


def test_planar_surface():
    """Validate features between points on a planar surface."""
    source = np.array([[0., 0., 0.]])
    target = np.array([[1., 0., 0.]])
    ns = np.array([[0., 0., 1.]])
    nt = np.array([[0., 0., 1.]])

    features, valid = compute_pair_features(source, target, ns, nt)

    assert valid.all()
    assert np.allclose(features, [[0, 0, 0]])

    print(f"Planar surface: {features[0]}")


def test_angled_normals():
    """Validate features for analytically known normal angles."""
    source = np.array([[0., 0., 0.]])
    target = np.array([[1., 0., 0.]])
    ns = np.array([[0., 0., 1.]])
    nt = np.array([[0., -0.5, np.sqrt(3) / 2]])

    features, valid = compute_pair_features(source, target, ns, nt)

    assert valid.all()
    assert np.allclose(features, [[0.5, 0, 0]])

    print(f"Angled normals: {features[0]}")


def test_degenerate_pairs():
    """Verify that undefined Darboux frames are detected."""
    source = np.array([[0., 0., 0.], [0., 0., 0.]])
    target = np.array([[0., 0., 0.], [0., 0., 1.]])
    ns = np.array([[0., 0., 1.], [0., 0., 1.]])
    nt = ns.copy()

    features, valid = compute_pair_features(source, target, ns, nt)

    assert not valid.any()
    assert np.isfinite(features).all()

    print(f"Degenerate pairs detected: {np.sum(~valid)}")


def test_rigid_invariance():
    """Verify translation and rotation invariance."""
    rng = np.random.default_rng(42)

    source = rng.normal(size=(10_000, 3))
    target = rng.normal(size=(10_000, 3))
    ns = rng.normal(size=(10_000, 3))
    nt = rng.normal(size=(10_000, 3))

    # normalize surface normals
    ns /= np.linalg.norm(ns, axis=1, keepdims=True)
    nt /= np.linalg.norm(nt, axis=1, keepdims=True)

    # calculate original features
    original, valid = compute_pair_features(source, target, ns, nt)

    # apply rigid transformation
    rotation = Rotation.from_euler("xyz", [30, 45, 60], degrees=True).as_matrix()
    translation = np.array([2., -3., 5.])

    source_transformed = source @ rotation.T + translation
    target_transformed = target @ rotation.T + translation
    ns_transformed = ns @ rotation.T
    nt_transformed = nt @ rotation.T

    # calculate transformed features
    transformed, transformed_valid = compute_pair_features(source_transformed, target_transformed, ns_transformed, nt_transformed)

    assert np.array_equal(valid, transformed_valid)

    errors = np.abs(original[valid] - transformed[valid])

    assert np.allclose(original[valid], transformed[valid], atol=1e-10)

    print(f"Rigid invariance mean error: {errors.mean():.2e}")
    print(f"Rigid invariance max error: {errors.max():.2e}")


def test_pair_ordering():
    """Verify invariance to source-target ordering."""
    rng = np.random.default_rng(42)

    source = rng.normal(size=(10_000, 3))
    target = rng.normal(size=(10_000, 3))
    ns = rng.normal(size=(10_000, 3))
    nt = rng.normal(size=(10_000, 3))

    ns /= np.linalg.norm(ns, axis=1, keepdims=True)
    nt /= np.linalg.norm(nt, axis=1, keepdims=True)

    original, valid = compute_pair_features(source, target, ns, nt)
    reversed_features, reversed_valid = compute_pair_features(target, source, nt, ns)

    assert np.array_equal(valid, reversed_valid)
    assert np.allclose(original[valid], reversed_features[valid], atol=1e-10)

    errors = np.abs(original[valid] - reversed_features[valid])

    print(f"Pair ordering max error: {errors.max():.2e}")


def main():
    """Validate pairwise geometric feature calculations."""
    test_planar_surface()
    test_angled_normals()
    test_degenerate_pairs()
    test_rigid_invariance()
    test_pair_ordering()

    print("\nAll pairwise feature validation checks passed.")


if __name__ == "__main__":
    main()