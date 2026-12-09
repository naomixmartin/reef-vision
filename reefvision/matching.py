import numpy as np
from scipy.spatial import cKDTree


def match_features(source: np.ndarray, target: np.ndarray, k: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Find nearest-neighbor correspondences in descriptor space."""
    if source.ndim != 2 or target.ndim != 2:
        raise ValueError("Descriptors must be two-dimensional")
    if source.shape[1] != target.shape[1]:
        raise ValueError("Descriptor dimensions must match")
    if not 1 <= k <= len(target):
        raise ValueError("Invalid number of feature neighbors")

    # construct descriptor search tree
    tree = cKDTree(target)

    # find nearest descriptors
    distances, indices = tree.query(source, k=k, workers=-1)

    # maintain consistent output dimensions
    if k == 1:
        distances = distances[:, None]
        indices = indices[:, None]

    return distances, indices