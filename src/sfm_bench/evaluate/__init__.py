"""Evaluation metrics module.

Provides functions to compute:
- Spatial coverage (vs ground truth laser scan)
- Pose accuracy (vs ground truth trajectories)
- Reprojection error (internal consistency)
"""

from sfm_bench.evaluate.coverage import CoverageResult, compute_spatial_coverage
from sfm_bench.evaluate.pose_accuracy import PoseAccuracyResult, compute_pose_accuracy
from sfm_bench.evaluate.reprojection import ReprojectionResult, compute_reprojection_error

__all__ = [
    "CoverageResult",
    "compute_spatial_coverage",
    "PoseAccuracyResult",
    "compute_pose_accuracy",
    "ReprojectionResult",
    "compute_reprojection_error",
]
