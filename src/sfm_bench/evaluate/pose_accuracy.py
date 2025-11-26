"""Pose accuracy computation against ground truth.

This module provides functions to compute camera pose accuracy by
comparing estimated poses from reconstruction to ground truth poses
from the LaMAR dataset.

Documentation:
    - Umeyama alignment: https://zpl.fi/aligning-point-patterns-with-kabsch-umeyama-algorithm/
    - LaMAR ground truth: https://lamar.ethz.ch/

Sample input:
    result = compute_pose_accuracy(reconstruction, frame_mapping)

Expected output:
    PoseAccuracyResult with translation and rotation error statistics
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from loguru import logger
from scipy.spatial.transform import Rotation


@dataclass
class PoseAccuracyResult:
    """Pose accuracy metrics compared to ground truth.

    Attributes:
        num_evaluated: Number of images with both estimated and GT pose
        num_total: Total registered images
        translation_error_mean_m: Mean translation error in meters
        translation_error_median_m: Median translation error in meters
        translation_error_std_m: Standard deviation of translation error
        rotation_error_mean_deg: Mean rotation error in degrees
        rotation_error_median_deg: Median rotation error in degrees
        rotation_error_std_deg: Standard deviation of rotation error
        per_image_errors: List of per-image error details
    """

    num_evaluated: int
    num_total: int
    translation_error_mean_m: float
    translation_error_median_m: float
    translation_error_std_m: float
    rotation_error_mean_deg: float
    rotation_error_median_deg: float
    rotation_error_std_deg: float
    per_image_errors: list[dict]


def compute_pose_accuracy(
    reconstruction,
    frame_mapping: dict[str, dict],
) -> PoseAccuracyResult:
    """Compare estimated camera poses to ground truth.

    Aligns reconstructed poses to GT coordinate frame using Umeyama alignment,
    then computes per-image translation and rotation errors.

    Args:
        reconstruction: pycolmap.Reconstruction object
        frame_mapping: Mapping from image filename to metadata including pose_gt

    Returns:
        PoseAccuracyResult with error statistics
    """
    if reconstruction is None:
        logger.warning("No reconstruction provided for pose accuracy")
        return _empty_result()

    # Collect pose pairs (estimated, ground truth)
    pose_pairs = []

    for image_id, image in reconstruction.images.items():
        filename = image.name

        if filename not in frame_mapping:
            continue

        gt_pose = frame_mapping[filename].get("pose_gt")
        if gt_pose is None:
            continue

        try:
            # Extract estimated pose (world-to-camera transform)
            # PyCOLMAP uses cam_from_world convention
            R_est = np.array(image.cam_from_world.rotation.matrix())
            t_est = np.array(image.cam_from_world.translation)

            # Ground truth pose
            R_gt = np.array(gt_pose["rotation"])
            t_gt = np.array(gt_pose["translation"])

            # Handle quaternion format if needed
            if R_gt.shape == (1, 4) or (len(R_gt.shape) == 1 and R_gt.shape[0] == 4):
                # Quaternion format [qw, qx, qy, qz] or [qx, qy, qz, qw]
                q = R_gt.flatten()
                if len(q) == 4:
                    # Assume wxyz format, convert to rotation matrix
                    R_gt = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()

            pose_pairs.append({
                "filename": filename,
                "R_est": R_est,
                "t_est": t_est,
                "R_gt": R_gt,
                "t_gt": t_gt,
            })
        except Exception as e:
            logger.debug(f"Failed to extract pose for {filename}: {e}")
            continue

    num_total = reconstruction.num_reg_images() if hasattr(reconstruction, 'num_reg_images') else len(reconstruction.images)

    if len(pose_pairs) < 3:
        logger.warning(f"Only {len(pose_pairs)} poses with GT - insufficient for alignment")
        return PoseAccuracyResult(
            num_evaluated=len(pose_pairs),
            num_total=num_total,
            translation_error_mean_m=float('nan'),
            translation_error_median_m=float('nan'),
            translation_error_std_m=float('nan'),
            rotation_error_mean_deg=float('nan'),
            rotation_error_median_deg=float('nan'),
            rotation_error_std_deg=float('nan'),
            per_image_errors=[],
        )

    # Align estimated poses to GT coordinate frame (Umeyama alignment)
    est_positions = np.array([_camera_position(p["R_est"], p["t_est"]) for p in pose_pairs])
    gt_positions = np.array([_camera_position(p["R_gt"], p["t_gt"]) for p in pose_pairs])

    scale, R_align, t_align = _umeyama_alignment(est_positions, gt_positions)

    logger.info(f"Pose alignment: scale={scale:.4f}")

    # Compute errors after alignment
    per_image_errors = []
    trans_errors = []
    rot_errors = []

    for pair in pose_pairs:
        # Transform estimated position to GT frame
        est_pos = _camera_position(pair["R_est"], pair["t_est"])
        aligned_pos = scale * (R_align @ est_pos) + t_align

        gt_pos = _camera_position(pair["R_gt"], pair["t_gt"])

        # Translation error
        trans_err = np.linalg.norm(aligned_pos - gt_pos)
        trans_errors.append(trans_err)

        # Rotation error (angle between rotations)
        R_est_aligned = R_align @ pair["R_est"]
        rot_err = _rotation_error_deg(R_est_aligned, pair["R_gt"])
        rot_errors.append(rot_err)

        per_image_errors.append({
            "filename": pair["filename"],
            "translation_error_m": float(trans_err),
            "rotation_error_deg": float(rot_err),
        })

    trans_errors = np.array(trans_errors)
    rot_errors = np.array(rot_errors)

    result = PoseAccuracyResult(
        num_evaluated=len(pose_pairs),
        num_total=num_total,
        translation_error_mean_m=float(np.mean(trans_errors)),
        translation_error_median_m=float(np.median(trans_errors)),
        translation_error_std_m=float(np.std(trans_errors)),
        rotation_error_mean_deg=float(np.mean(rot_errors)),
        rotation_error_median_deg=float(np.median(rot_errors)),
        rotation_error_std_deg=float(np.std(rot_errors)),
        per_image_errors=per_image_errors,
    )

    logger.info(
        f"Pose accuracy: trans={result.translation_error_median_m*100:.1f}cm (median), "
        f"rot={result.rotation_error_median_deg:.2f}deg (median), "
        f"n={result.num_evaluated}/{result.num_total}"
    )

    return result


def _empty_result() -> PoseAccuracyResult:
    """Return empty result for edge cases."""
    return PoseAccuracyResult(
        num_evaluated=0,
        num_total=0,
        translation_error_mean_m=float('nan'),
        translation_error_median_m=float('nan'),
        translation_error_std_m=float('nan'),
        rotation_error_mean_deg=float('nan'),
        rotation_error_median_deg=float('nan'),
        rotation_error_std_deg=float('nan'),
        per_image_errors=[],
    )


def _camera_position(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Extract camera center from rotation and translation.

    The camera center C in world coordinates is: C = -R^T * t

    Args:
        R: 3x3 rotation matrix (world-to-camera)
        t: 3x1 translation vector (world-to-camera)

    Returns:
        3D camera center position
    """
    return -R.T @ t


def _umeyama_alignment(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute similarity transform (scale, rotation, translation) from src to dst.

    Implements Umeyama's method for finding the optimal similarity transform
    that minimizes the sum of squared distances between corresponding points.

    Args:
        src: (N, 3) source points
        dst: (N, 3) destination points

    Returns:
        Tuple of (scale, rotation_matrix, translation_vector)
    """
    assert src.shape == dst.shape
    n = src.shape[0]

    # Center the points
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_centered = src - src_mean
    dst_centered = dst - dst_mean

    # Compute variances
    src_var = np.sum(src_centered ** 2) / n

    # Compute rotation via SVD
    H = src_centered.T @ dst_centered / n
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    # Ensure proper rotation (det = 1)
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        S[-1] *= -1
        R = Vt.T @ U.T

    # Compute scale
    scale = np.sum(S) / src_var if src_var > 1e-10 else 1.0

    # Compute translation
    t = dst_mean - scale * (R @ src_mean)

    return scale, R, t


def _rotation_error_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    """Compute angular difference between two rotation matrices in degrees.

    Args:
        R1: 3x3 rotation matrix
        R2: 3x3 rotation matrix

    Returns:
        Angular difference in degrees
    """
    R_diff = R1 @ R2.T
    trace = np.trace(R_diff)
    # Clamp for numerical stability
    cos_angle = np.clip((trace - 1) / 2, -1, 1)
    angle_rad = np.arccos(cos_angle)
    return np.degrees(angle_rad)


if __name__ == "__main__":
    """Validation: Test pose accuracy computation."""
    import sys

    all_validation_failures = []
    total_tests = 0

    # Test 1: PoseAccuracyResult dataclass
    total_tests += 1
    try:
        result = PoseAccuracyResult(
            num_evaluated=50,
            num_total=100,
            translation_error_mean_m=0.05,
            translation_error_median_m=0.04,
            translation_error_std_m=0.02,
            rotation_error_mean_deg=1.5,
            rotation_error_median_deg=1.2,
            rotation_error_std_deg=0.5,
            per_image_errors=[],
        )
        if result.num_evaluated != 50:
            all_validation_failures.append("Test 1: num_evaluated mismatch")
    except Exception as e:
        all_validation_failures.append(f"Test 1: PoseAccuracyResult creation failed: {e}")

    # Test 2: Camera position extraction
    total_tests += 1
    try:
        R = np.eye(3)
        t = np.array([1.0, 2.0, 3.0])
        pos = _camera_position(R, t)
        expected = -t
        if not np.allclose(pos, expected):
            all_validation_failures.append(
                f"Test 2: Camera position wrong, expected {expected}, got {pos}"
            )
    except Exception as e:
        all_validation_failures.append(f"Test 2: Camera position failed: {e}")

    # Test 3: Umeyama alignment - identity case
    total_tests += 1
    try:
        points = np.random.randn(10, 3)
        scale, R, t = _umeyama_alignment(points, points)
        if abs(scale - 1.0) > 1e-6:
            all_validation_failures.append(
                f"Test 3: Scale should be 1.0, got {scale}"
            )
        if not np.allclose(R, np.eye(3), atol=1e-6):
            all_validation_failures.append("Test 3: R should be identity")
        if not np.allclose(t, np.zeros(3), atol=1e-6):
            all_validation_failures.append("Test 3: t should be zero")
    except Exception as e:
        all_validation_failures.append(f"Test 3: Umeyama identity test failed: {e}")

    # Test 4: Umeyama alignment - scale case
    total_tests += 1
    try:
        src = np.random.randn(10, 3)
        dst = src * 2.0  # Scale by 2
        scale, R, t = _umeyama_alignment(src, dst)
        if abs(scale - 2.0) > 0.1:
            all_validation_failures.append(
                f"Test 4: Scale should be ~2.0, got {scale}"
            )
    except Exception as e:
        all_validation_failures.append(f"Test 4: Umeyama scale test failed: {e}")

    # Test 5: Rotation error - identical rotations
    total_tests += 1
    try:
        R = Rotation.from_euler('xyz', [10, 20, 30], degrees=True).as_matrix()
        error = _rotation_error_deg(R, R)
        # Use 1e-5 tolerance for floating-point precision in matrix operations
        if error > 1e-5:
            all_validation_failures.append(
                f"Test 5: Identical rotations should have ~0 error, got {error}"
            )
    except Exception as e:
        all_validation_failures.append(f"Test 5: Rotation error test failed: {e}")

    # Test 6: Rotation error - 90 degree difference
    total_tests += 1
    try:
        R1 = np.eye(3)
        R2 = Rotation.from_euler('z', 90, degrees=True).as_matrix()
        error = _rotation_error_deg(R1, R2)
        if abs(error - 90.0) > 1.0:
            all_validation_failures.append(
                f"Test 6: Expected ~90 degree error, got {error}"
            )
    except Exception as e:
        all_validation_failures.append(f"Test 6: 90 degree rotation test failed: {e}")

    # Final result
    if all_validation_failures:
        print(f"VALIDATION FAILED - {len(all_validation_failures)} of {total_tests} tests failed:")
        for failure in all_validation_failures:
            print(f"  - {failure}")
        sys.exit(1)
    else:
        print(f"VALIDATION PASSED - All {total_tests} tests produced expected results")
        sys.exit(0)
