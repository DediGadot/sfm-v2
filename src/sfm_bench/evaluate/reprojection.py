"""Reprojection error computation.

This module provides functions to compute reprojection error statistics
from COLMAP reconstructions. Reprojection error measures internal
consistency - how well 3D points project back onto their observed
2D feature locations.

Documentation:
    - COLMAP error metrics: https://colmap.github.io/format.html

Sample input:
    result = compute_reprojection_error(reconstruction)

Expected output:
    ReprojectionResult with mean, median, std error in pixels
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from loguru import logger


@dataclass
class ReprojectionResult:
    """Reprojection error statistics.

    Attributes:
        mean_error_px: Mean reprojection error in pixels
        median_error_px: Median reprojection error in pixels
        std_error_px: Standard deviation of error
        max_error_px: Maximum error
        num_observations: Total number of 2D observations
        num_points3d: Number of 3D points
    """

    mean_error_px: float
    median_error_px: float
    std_error_px: float
    max_error_px: float
    num_observations: int
    num_points3d: int


def compute_reprojection_error(reconstruction) -> ReprojectionResult:
    """Compute detailed reprojection error statistics.

    Reprojection error measures internal consistency: how well 3D points
    project back onto their observed 2D feature locations in each image.
    Lower is better - typically < 1px is good.

    Args:
        reconstruction: pycolmap.Reconstruction object

    Returns:
        ReprojectionResult with error statistics
    """
    if reconstruction is None:
        logger.warning("No reconstruction provided for reprojection error")
        return ReprojectionResult(
            mean_error_px=0.0,
            median_error_px=0.0,
            std_error_px=0.0,
            max_error_px=0.0,
            num_observations=0,
            num_points3d=0,
        )

    errors = []

    for point3d in reconstruction.points3D.values():
        # point3d.error is the mean squared error for this point
        # Each observation contributes to the error
        track_length = len(point3d.track.elements)
        if track_length > 0:
            # Expand the error for each observation
            errors.extend([point3d.error] * track_length)

    if not errors:
        logger.warning("No 3D points with valid tracks")
        return ReprojectionResult(
            mean_error_px=0.0,
            median_error_px=0.0,
            std_error_px=0.0,
            max_error_px=0.0,
            num_observations=0,
            num_points3d=reconstruction.num_points3D() if hasattr(reconstruction, 'num_points3D') else 0,
        )

    errors = np.array(errors)

    result = ReprojectionResult(
        mean_error_px=float(np.mean(errors)),
        median_error_px=float(np.median(errors)),
        std_error_px=float(np.std(errors)),
        max_error_px=float(np.max(errors)),
        num_observations=len(errors),
        num_points3d=reconstruction.num_points3D() if hasattr(reconstruction, 'num_points3D') else len(reconstruction.points3D),
    )

    logger.info(
        f"Reprojection error: mean={result.mean_error_px:.3f}px, "
        f"median={result.median_error_px:.3f}px, "
        f"observations={result.num_observations:,}"
    )

    return result


def compute_reprojection_error_from_file(sparse_dir) -> ReprojectionResult:
    """Compute reprojection error by loading reconstruction from disk.

    Args:
        sparse_dir: Path to sparse model directory

    Returns:
        ReprojectionResult with error statistics
    """
    from pathlib import Path

    from sfm_bench.reconstruct.pipeline import load_reconstruction

    sparse_dir = Path(sparse_dir)
    reconstruction = load_reconstruction(sparse_dir)

    if reconstruction is None:
        # Try parsing text files directly
        return _compute_from_text_files(sparse_dir)

    return compute_reprojection_error(reconstruction)


def _compute_from_text_files(sparse_dir) -> ReprojectionResult:
    """Compute reprojection error from COLMAP text files.

    Fallback when PyCOLMAP is not available.
    """
    from pathlib import Path

    points_file = Path(sparse_dir) / "points3D.txt"
    if not points_file.exists():
        logger.warning(f"points3D.txt not found at {points_file}")
        return ReprojectionResult(
            mean_error_px=0.0,
            median_error_px=0.0,
            std_error_px=0.0,
            max_error_px=0.0,
            num_observations=0,
            num_points3d=0,
        )

    errors = []
    num_points = 0

    with open(points_file) as f:
        for line in f:
            line = line.strip()
            if line.startswith('#') or not line:
                continue

            parts = line.split()
            if len(parts) >= 8:
                # Format: POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]
                try:
                    error = float(parts[7])
                    # Track is pairs of (IMAGE_ID, POINT2D_IDX)
                    track_length = (len(parts) - 8) // 2
                    if track_length > 0:
                        errors.extend([error] * track_length)
                    num_points += 1
                except (ValueError, IndexError):
                    continue

    if not errors:
        return ReprojectionResult(
            mean_error_px=0.0,
            median_error_px=0.0,
            std_error_px=0.0,
            max_error_px=0.0,
            num_observations=0,
            num_points3d=num_points,
        )

    errors = np.array(errors)

    return ReprojectionResult(
        mean_error_px=float(np.mean(errors)),
        median_error_px=float(np.median(errors)),
        std_error_px=float(np.std(errors)),
        max_error_px=float(np.max(errors)),
        num_observations=len(errors),
        num_points3d=num_points,
    )


if __name__ == "__main__":
    """Validation: Test reprojection error computation."""
    import sys

    all_validation_failures = []
    total_tests = 0

    # Test 1: ReprojectionResult dataclass
    total_tests += 1
    try:
        result = ReprojectionResult(
            mean_error_px=0.5,
            median_error_px=0.4,
            std_error_px=0.2,
            max_error_px=2.0,
            num_observations=10000,
            num_points3d=5000,
        )
        if result.mean_error_px != 0.5:
            all_validation_failures.append("Test 1: mean_error_px mismatch")
        if result.num_observations != 10000:
            all_validation_failures.append("Test 1: num_observations mismatch")
    except Exception as e:
        all_validation_failures.append(f"Test 1: ReprojectionResult creation failed: {e}")

    # Test 2: Handle None reconstruction
    total_tests += 1
    try:
        result = compute_reprojection_error(None)
        if result.mean_error_px != 0.0:
            all_validation_failures.append("Test 2: None reconstruction should return 0")
        if result.num_observations != 0:
            all_validation_failures.append("Test 2: None should have 0 observations")
    except Exception as e:
        all_validation_failures.append(f"Test 2: None handling failed: {e}")

    # Test 3: Mock reconstruction object
    total_tests += 1
    try:
        class MockTrack:
            def __init__(self, length):
                self.elements = [None] * length

        class MockPoint3D:
            def __init__(self, error, track_length):
                self.error = error
                self.track = MockTrack(track_length)

        class MockReconstruction:
            def __init__(self):
                self.points3D = {
                    1: MockPoint3D(0.5, 3),
                    2: MockPoint3D(0.8, 2),
                    3: MockPoint3D(0.3, 5),
                }

            def num_points3D(self):
                return len(self.points3D)

        mock_recon = MockReconstruction()
        result = compute_reprojection_error(mock_recon)

        # Expected: (0.5*3 + 0.8*2 + 0.3*5) / 10 = (1.5 + 1.6 + 1.5) / 10 = 0.46
        expected_mean = (0.5 * 3 + 0.8 * 2 + 0.3 * 5) / 10
        if abs(result.mean_error_px - expected_mean) > 0.01:
            all_validation_failures.append(
                f"Test 3: Expected mean ~{expected_mean:.3f}, got {result.mean_error_px:.3f}"
            )
        if result.num_observations != 10:
            all_validation_failures.append(
                f"Test 3: Expected 10 observations, got {result.num_observations}"
            )
        if result.num_points3d != 3:
            all_validation_failures.append(
                f"Test 3: Expected 3 points, got {result.num_points3d}"
            )
    except Exception as e:
        all_validation_failures.append(f"Test 3: Mock reconstruction test failed: {e}")

    # Final result
    if all_validation_failures:
        print(f"VALIDATION FAILED - {len(all_validation_failures)} of {total_tests} tests failed:")
        for failure in all_validation_failures:
            print(f"  - {failure}")
        sys.exit(1)
    else:
        print(f"VALIDATION PASSED - All {total_tests} tests produced expected results")
        sys.exit(0)
