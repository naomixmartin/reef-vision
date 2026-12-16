import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from reefvision.geometry.registration import estimate_rigid_transform, transform_points


def find_correspondences(source, target_tree, max_distance, source_normals=None, target_normals=None, max_normal_angle=None):
    """Find spatial correspondences and reject unreliable matches."""
    distances, indices = target_tree.query(source, k=1, workers=-1)

    # reject distant correspondences
    valid = distances <= max_distance

    # optionally reject inconsistent surface normals
    if max_normal_angle is not None:
        if source_normals is None or target_normals is None:
            raise ValueError("Normal rejection requires source and target normals")

        matched_normals = target_normals[indices]
        similarities = np.sum(source_normals * matched_normals, axis=1)
        similarities = np.clip(similarities, -1, 1)
        valid &= similarities >= np.cos(np.deg2rad(max_normal_angle))

    return indices, distances, valid


def estimate_point_to_plane(source, target, target_normals):
    """Estimate an incremental rigid transformation using point-to-plane residuals."""
    # construct the linear least-squares system
    A = np.column_stack((np.cross(source, target_normals), target_normals))
    b = np.sum(target_normals * (target - source), axis=1)

    # solve for rotation and translation increments
    x, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)

    if rank < 6:
        raise ValueError("Degenerate point-to-plane configuration")

    # convert the rotation vector into a proper rotation matrix
    R = Rotation.from_rotvec(x[:3]).as_matrix()
    t = x[3:]

    return R, t


def icp_registration(
    source,
    target,
    R_init=None,
    t_init=None,
    source_normals=None,
    target_normals=None,
    method="point_to_point",
    max_distance=0.03,
    max_normal_angle=None,
    max_iterations=50,
    rotation_tolerance=1e-6,
    translation_tolerance=1e-6
):
    """Refine a rigid transformation using iterative closest point."""
    if method not in ("point_to_point", "point_to_plane"):
        raise ValueError("Invalid ICP method")

    if method == "point_to_plane" and target_normals is None:
        raise ValueError("Point-to-plane ICP requires target normals")

    if max_distance <= 0 or max_iterations < 1:
        raise ValueError("Invalid ICP parameters")

    if max_normal_angle is not None and not 0 <= max_normal_angle <= 180:
        raise ValueError("Invalid normal angle threshold")

    R = np.eye(3) if R_init is None else R_init.copy()
    t = np.zeros(3) if t_init is None else t_init.copy()

    # build the target spatial index once
    target_tree = cKDTree(target)

    history = []
    converged = False
    stop_reason = "iteration_limit"

    for iteration in range(max_iterations):

        # apply the current transformation
        transformed = transform_points(source, R, t)
        transformed_normals = None if source_normals is None else source_normals @ R.T

        # find and filter spatial correspondences
        indices, distances, valid = find_correspondences(
            transformed, target_tree, max_distance,
            transformed_normals, target_normals, max_normal_angle
        )

        count = np.count_nonzero(valid)
        min_count = 6 if method == "point_to_plane" else 3

        if count < min_count:
            stop_reason = "insufficient_correspondences"
            break

        matched_source = transformed[valid]
        matched_target = target[indices[valid]]

        # estimate the incremental transformation
        try:
            if method == "point_to_point":
                delta_R, delta_t = estimate_rigid_transform(matched_source, matched_target)
            else:
                matched_normals = target_normals[indices[valid]]
                delta_R, delta_t = estimate_point_to_plane(matched_source, matched_target, matched_normals)

        except (ValueError, np.linalg.LinAlgError) as error:
            stop_reason = f"degenerate_update: {error}"
            break

        if not np.isfinite(delta_R).all() or not np.isfinite(delta_t).all():
            stop_reason = "nonfinite_update"
            break

        # compose rigid transformations
        R = delta_R @ R
        t = delta_R @ t + delta_t

        # measure the size of the incremental transformation
        rotation_step = Rotation.from_matrix(delta_R).magnitude()
        translation_step = np.linalg.norm(delta_t)

        history.append({
            "iteration": iteration + 1,
            "correspondence_count": count,
            "fitness": count / len(source),
            "rmse": np.sqrt(np.mean(distances[valid] ** 2)),
            "rotation_step": rotation_step,
            "translation_step": translation_step
        })

        # stop when the transformation stabilizes
        if rotation_step < rotation_tolerance and translation_step < translation_tolerance:
            converged = True
            stop_reason = "converged"
            break

    # evaluate the final transformation
    transformed = transform_points(source, R, t)
    transformed_normals = None if source_normals is None else source_normals @ R.T

    indices, distances, valid = find_correspondences(
        transformed, target_tree, max_distance,
        transformed_normals, target_normals, max_normal_angle
    )

    count = np.count_nonzero(valid)

    return {
        "R": R,
        "t": t,
        "iterations": len(history),
        "converged": converged,
        "stop_reason": stop_reason,
        "correspondence_count": count,
        "fitness": count / len(source),
        "rmse": np.sqrt(np.mean(distances[valid] ** 2)) if count else np.inf,
        "history": history
    }