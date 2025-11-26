"""Spatial coverage computation against ground truth.

This module provides functions to compute spatial coverage by comparing
the reconstructed 3D point cloud to a ground truth laser scan. Coverage
is measured as the fraction of ground truth space that has corresponding
reconstructed points.

Documentation:
    - Open3D: http://www.open3d.org/docs/
    - LaMAR laser scans: https://lamar.ethz.ch/

Sample input:
    result = compute_spatial_coverage(reconstructed_points, gt_path, voxel_size=0.1)

Expected output:
    CoverageResult with coverage ratio and volume statistics
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from loguru import logger


@dataclass
class CoverageResult:
    """Spatial coverage metrics.

    Attributes:
        voxel_size_m: Voxel size used for discretization (meters)
        reconstructed_voxels: Number of voxels with reconstructed points
        ground_truth_voxels: Number of voxels with ground truth points
        coverage_ratio: Fraction of GT space covered (reconstructed / GT)
        reconstructed_volume_m3: Approximate reconstructed volume
        ground_truth_volume_m3: Approximate ground truth volume
    """

    voxel_size_m: float
    reconstructed_voxels: int
    ground_truth_voxels: int
    coverage_ratio: float
    reconstructed_volume_m3: float
    ground_truth_volume_m3: float


def compute_spatial_coverage(
    reconstructed_points: np.ndarray,
    ground_truth_path: Path,
    voxel_size_m: float = 0.1,
) -> CoverageResult:
    """Compute spatial coverage by voxelizing both point clouds.

    Coverage is computed as the ratio of voxels occupied in both the
    reconstruction and ground truth to voxels occupied only in ground truth.

    Coverage = |reconstructed_voxels ∩ gt_voxels| / |gt_voxels|

    Args:
        reconstructed_points: (N, 3) array of XYZ coordinates from reconstruction
        ground_truth_path: Path to ground truth point cloud (PLY/PCD/etc)
        voxel_size_m: Voxel size in meters (default 10cm)

    Returns:
        CoverageResult with coverage ratio and volumes
    """
    # Load ground truth point cloud
    gt_points = _load_point_cloud(ground_truth_path)

    if gt_points is None or len(gt_points) == 0:
        logger.error(f"Failed to load ground truth from {ground_truth_path}")
        return CoverageResult(
            voxel_size_m=voxel_size_m,
            reconstructed_voxels=0,
            ground_truth_voxels=0,
            coverage_ratio=0.0,
            reconstructed_volume_m3=0.0,
            ground_truth_volume_m3=0.0,
        )

    logger.info(
        f"Coverage analysis: {len(reconstructed_points):,} reconstructed, "
        f"{len(gt_points):,} ground truth points"
    )

    # Voxelize both point clouds
    recon_voxels = _voxelize(reconstructed_points, voxel_size_m)
    gt_voxels = _voxelize(gt_points, voxel_size_m)

    # Coverage = intersection / ground truth
    covered_voxels = recon_voxels & gt_voxels

    coverage_ratio = len(covered_voxels) / len(gt_voxels) if gt_voxels else 0.0

    voxel_volume = voxel_size_m ** 3

    result = CoverageResult(
        voxel_size_m=voxel_size_m,
        reconstructed_voxels=len(recon_voxels),
        ground_truth_voxels=len(gt_voxels),
        coverage_ratio=coverage_ratio,
        reconstructed_volume_m3=len(recon_voxels) * voxel_volume,
        ground_truth_volume_m3=len(gt_voxels) * voxel_volume,
    )

    logger.info(
        f"Coverage: {coverage_ratio:.1%} "
        f"({len(covered_voxels):,}/{len(gt_voxels):,} voxels at {voxel_size_m*100:.0f}cm)"
    )

    return result


def _load_point_cloud(path: Path) -> np.ndarray | None:
    """Load point cloud from file.

    Supports PLY, PCD, and other formats via Open3D.

    Args:
        path: Path to point cloud file

    Returns:
        (N, 3) numpy array of XYZ coordinates, or None on failure
    """
    path = Path(path)

    if not path.exists():
        logger.error(f"Point cloud file not found: {path}")
        return None

    # Try Open3D first
    try:
        import open3d as o3d
        cloud = o3d.io.read_point_cloud(str(path))
        points = np.asarray(cloud.points)
        if len(points) > 0:
            return points
    except ImportError:
        logger.debug("Open3D not available, trying fallback loaders")
    except Exception as e:
        logger.debug(f"Open3D failed: {e}")

    # Fallback for PLY files
    if path.suffix.lower() == '.ply':
        return _load_ply_fallback(path)

    # Fallback for simple text formats
    if path.suffix.lower() in ['.txt', '.xyz']:
        return _load_xyz_fallback(path)

    logger.error(f"Unsupported point cloud format: {path.suffix}")
    return None


def _load_ply_fallback(path: Path) -> np.ndarray | None:
    """Simple PLY loader without Open3D."""
    try:
        with open(path, 'rb') as f:
            # Read header
            header_lines = []
            while True:
                line = f.readline().decode('ascii', errors='ignore').strip()
                header_lines.append(line)
                if line == 'end_header':
                    break

            # Parse header
            vertex_count = 0
            is_binary = False
            for line in header_lines:
                if line.startswith('element vertex'):
                    vertex_count = int(line.split()[-1])
                if 'binary' in line:
                    is_binary = True

            if vertex_count == 0:
                return None

            # Read data
            if is_binary:
                # Binary format - read floats
                data = np.fromfile(f, dtype=np.float32, count=vertex_count * 3)
                points = data.reshape(-1, 3)
            else:
                # ASCII format
                points = []
                for _ in range(vertex_count):
                    line = f.readline().decode('ascii', errors='ignore').strip()
                    if line:
                        parts = line.split()
                        if len(parts) >= 3:
                            points.append([float(parts[0]), float(parts[1]), float(parts[2])])
                points = np.array(points)

            return points if len(points) > 0 else None

    except Exception as e:
        logger.debug(f"PLY fallback failed: {e}")
        return None


def _load_xyz_fallback(path: Path) -> np.ndarray | None:
    """Load simple XYZ text format."""
    try:
        points = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):
                    parts = line.split()
                    if len(parts) >= 3:
                        points.append([float(parts[0]), float(parts[1]), float(parts[2])])
        return np.array(points) if points else None
    except Exception as e:
        logger.debug(f"XYZ fallback failed: {e}")
        return None


def _voxelize(points: np.ndarray, voxel_size: float) -> set[tuple[int, int, int]]:
    """Convert points to set of occupied voxel indices.

    Args:
        points: (N, 3) array of XYZ coordinates
        voxel_size: Size of each voxel in same units as points

    Returns:
        Set of (i, j, k) voxel indices
    """
    if len(points) == 0:
        return set()

    # Quantize to voxel grid
    voxel_indices = np.floor(points / voxel_size).astype(np.int32)

    # Convert to set of tuples for set operations
    return set(map(tuple, voxel_indices))


def extract_points_from_reconstruction(reconstruction) -> np.ndarray:
    """Extract 3D point coordinates from a COLMAP reconstruction.

    Args:
        reconstruction: pycolmap.Reconstruction object

    Returns:
        (N, 3) array of XYZ coordinates
    """
    if reconstruction is None:
        return np.zeros((0, 3))

    points = []
    for point3d in reconstruction.points3D.values():
        points.append(point3d.xyz)

    if not points:
        return np.zeros((0, 3))

    return np.array(points)


if __name__ == "__main__":
    """Validation: Test coverage computation."""
    import sys
    import tempfile

    all_validation_failures = []
    total_tests = 0

    # Test 1: CoverageResult dataclass
    total_tests += 1
    try:
        result = CoverageResult(
            voxel_size_m=0.1,
            reconstructed_voxels=1000,
            ground_truth_voxels=2000,
            coverage_ratio=0.5,
            reconstructed_volume_m3=1.0,
            ground_truth_volume_m3=2.0,
        )
        if result.coverage_ratio != 0.5:
            all_validation_failures.append("Test 1: coverage_ratio mismatch")
    except Exception as e:
        all_validation_failures.append(f"Test 1: CoverageResult creation failed: {e}")

    # Test 2: Voxelize - simple case
    total_tests += 1
    try:
        points = np.array([
            [0.05, 0.05, 0.05],  # Voxel (0, 0, 0)
            [0.15, 0.05, 0.05],  # Voxel (1, 0, 0)
            [0.15, 0.15, 0.15],  # Voxel (1, 1, 1)
        ])
        voxels = _voxelize(points, 0.1)
        expected = {(0, 0, 0), (1, 0, 0), (1, 1, 1)}
        if voxels != expected:
            all_validation_failures.append(
                f"Test 2: Expected voxels {expected}, got {voxels}"
            )
    except Exception as e:
        all_validation_failures.append(f"Test 2: Voxelize failed: {e}")

    # Test 3: Voxelize - duplicate points same voxel
    total_tests += 1
    try:
        points = np.array([
            [0.01, 0.02, 0.03],  # All in voxel (0, 0, 0)
            [0.04, 0.05, 0.06],
            [0.07, 0.08, 0.09],
        ])
        voxels = _voxelize(points, 0.1)
        if len(voxels) != 1:
            all_validation_failures.append(
                f"Test 3: Expected 1 voxel, got {len(voxels)}"
            )
    except Exception as e:
        all_validation_failures.append(f"Test 3: Duplicate voxel test failed: {e}")

    # Test 4: Coverage ratio calculation
    total_tests += 1
    try:
        # Create temporary PLY file with simple points
        with tempfile.NamedTemporaryFile(suffix='.xyz', delete=False, mode='w') as f:
            # Ground truth: 3x3x3 grid
            for x in range(3):
                for y in range(3):
                    for z in range(3):
                        f.write(f"{x*0.1+0.05} {y*0.1+0.05} {z*0.1+0.05}\n")
            gt_path = Path(f.name)

        # Reconstructed: only 2x2x2 corner
        recon_points = np.array([
            [x * 0.1 + 0.05, y * 0.1 + 0.05, z * 0.1 + 0.05]
            for x in range(2) for y in range(2) for z in range(2)
        ])

        result = compute_spatial_coverage(recon_points, gt_path, voxel_size_m=0.1)

        # Coverage should be 8/27 ≈ 0.296
        expected_coverage = 8 / 27
        if abs(result.coverage_ratio - expected_coverage) > 0.05:
            all_validation_failures.append(
                f"Test 4: Expected coverage ~{expected_coverage:.3f}, got {result.coverage_ratio:.3f}"
            )

        # Cleanup
        gt_path.unlink()

    except Exception as e:
        all_validation_failures.append(f"Test 4: Coverage calculation failed: {e}")

    # Test 5: Empty points handling
    total_tests += 1
    try:
        empty_points = np.zeros((0, 3))
        voxels = _voxelize(empty_points, 0.1)
        if len(voxels) != 0:
            all_validation_failures.append("Test 5: Empty points should give empty voxels")
    except Exception as e:
        all_validation_failures.append(f"Test 5: Empty points handling failed: {e}")

    # Final result
    if all_validation_failures:
        print(f"VALIDATION FAILED - {len(all_validation_failures)} of {total_tests} tests failed:")
        for failure in all_validation_failures:
            print(f"  - {failure}")
        sys.exit(1)
    else:
        print(f"VALIDATION PASSED - All {total_tests} tests produced expected results")
        sys.exit(0)
