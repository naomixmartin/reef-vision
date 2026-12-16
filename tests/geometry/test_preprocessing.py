from pathlib import Path

import numpy as np

from reefvision.geometry.io import load_point_cloud


def main():
    """Validate saved preprocessed point clouds."""
    files = sorted(Path("data/processed/C5").glob("*.npz"))

    if not files:
        raise FileNotFoundError("No processed point clouds found")

    for path in files:
        data = load_point_cloud(path)

        points = data["points"]
        normals = data["normals"]
        variation = data["variation"]

        # validate array dimensions
        assert points.ndim == 2 and points.shape[1] == 3
        assert len(points) > 0
        assert normals.shape == points.shape
        assert variation.shape == (len(points),)

        # validate numerical values
        assert np.isfinite(points).all()
        assert np.isfinite(normals).all()
        assert np.isfinite(variation).all()
        assert np.allclose(np.linalg.norm(normals, axis=1), 1)
        assert np.all(variation >= 0)
        assert np.all(variation <= 1 / 3 + 1e-12)

        print(f"\n{path.name}")
        print(f"Points: {len(points):,}")
        print(f"Normals: {len(normals):,}")
        print(f"Surface variation: {variation.min():.6f} to {variation.max():.6f}")
        print(f"File size: {path.stat().st_size / 1e6:.2f} MB")
        print("All validation checks passed.")


if __name__ == "__main__":
    main()