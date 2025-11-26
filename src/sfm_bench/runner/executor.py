"""Experiment executor - main pipeline orchestration.

This module provides the main executor that orchestrates the full
experiment pipeline: ingest -> sample -> aggregate -> reconstruct -> evaluate -> report.

Documentation:
    - Pipeline architecture: See docs/plans/ for design documents

Sample input:
    result = run_experiment(config, data_dir, output_dir)

Expected output:
    ExecutorResult with success status, output paths, and metrics
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from sfm_bench.config import ExperimentConfig
from sfm_bench.evaluate.coverage import CoverageResult, compute_spatial_coverage, extract_points_from_reconstruction
from sfm_bench.evaluate.pose_accuracy import PoseAccuracyResult, compute_pose_accuracy
from sfm_bench.evaluate.reprojection import ReprojectionResult, compute_reprojection_error
from sfm_bench.ingest.capture import SessionData, load_session
from sfm_bench.reconstruct.aggregate import AggregatedVisits, aggregate_visits
from sfm_bench.reconstruct.pipeline import ReconstructionResult, run_reconstruction
from sfm_bench.report.generator import ExperimentResults, generate_markdown_report, save_results_json
from sfm_bench.sampling.frame_sampler import SampledSession, subsample_session


@dataclass
class ExecutorResult:
    """Final output from experiment execution.

    Attributes:
        success: Whether the experiment completed successfully
        output_path: Path to experiment output directory
        results: Full ExperimentResults object (if successful)
        error_message: Error message if failed
    """

    success: bool
    output_path: Path
    results: ExperimentResults | None
    error_message: str | None = None


def run_experiment(
    config: ExperimentConfig,
    data_dir: Path,
    output_dir: Path,
    ground_truth_path: Path | None = None,
) -> ExecutorResult:
    """Execute complete experiment pipeline.

    Pipeline stages:
        1. Ingest: Load sessions from LaMAR
        2. Sample: Subsample frames based on FPS config
        3. Aggregate: Combine all visits into single image set
        4. Reconstruct: Run COLMAP on aggregated images
        5. Evaluate: Compute coverage, pose accuracy, reprojection error
        6. Report: Generate JSON and Markdown outputs

    Args:
        config: Experiment configuration
        data_dir: Path to LaMAR data root
        output_dir: Where to store all outputs
        ground_truth_path: Path to laser scan for coverage (auto-detected if None)

    Returns:
        ExecutorResult with success status and output paths
    """
    experiment_dir = output_dir / config.experiment_id()
    experiment_dir.mkdir(parents=True, exist_ok=True)

    # Save frozen config
    config_path = experiment_dir / "config.json"
    config_path.write_text(config.model_dump_json(indent=2))

    timing = {}

    logger.info("=" * 60)
    logger.info(f"EXPERIMENT: {config.name}")
    logger.info(f"ID: {config.experiment_id()}")
    logger.info(f"Output: {experiment_dir}")
    logger.info("=" * 60)

    try:
        # Stage 1: Ingest
        t0 = time.time()
        logger.info("")
        logger.info("STAGE 1/6: Loading sessions")
        logger.info("-" * 40)

        sessions: list[SessionData] = []
        for visit in config.visits:
            session = load_session(
                data_dir=data_dir,
                location=visit.session.location.value,
                session_id=visit.session.session_id,
            )
            sessions.append(session)

        timing["ingest"] = time.time() - t0

        # Stage 2: Sample
        t0 = time.time()
        logger.info("")
        logger.info("STAGE 2/6: Subsampling frames")
        logger.info("-" * 40)

        sampled_sessions: list[SampledSession] = []
        for visit, session in zip(config.visits, sessions):
            sampled = subsample_session(session, visit.sampling)
            sampled_sessions.append(sampled)

        total_frames = sum(len(s.frames) for s in sampled_sessions)
        logger.info(f"Total frames after sampling: {total_frames}")

        timing["sampling"] = time.time() - t0

        # Stage 3: Aggregate
        t0 = time.time()
        logger.info("")
        logger.info("STAGE 3/6: Aggregating visits")
        logger.info("-" * 40)

        aggregated = aggregate_visits(
            sampled_sessions=sampled_sessions,
            output_dir=experiment_dir / "aggregated",
        )

        timing["aggregate"] = time.time() - t0

        # Stage 4: Reconstruct
        t0 = time.time()
        logger.info("")
        logger.info("STAGE 4/6: Running COLMAP reconstruction")
        logger.info("-" * 40)

        recon_result = run_reconstruction(
            images_dir=aggregated.images_dir,
            output_dir=experiment_dir / "reconstruction",
            config=config.reconstruct,
        )

        timing["reconstruction"] = time.time() - t0

        if not recon_result.success:
            raise RuntimeError(f"Reconstruction failed: {recon_result.error_message}")

        # Stage 5: Evaluate
        t0 = time.time()
        logger.info("")
        logger.info("STAGE 5/6: Computing metrics")
        logger.info("-" * 40)

        coverage_result = None
        pose_result = None
        reproj_result = None

        # 5a: Reprojection error (always available if reconstruction succeeded)
        if config.metrics.reprojection_error and recon_result.reconstruction:
            reproj_result = compute_reprojection_error(recon_result.reconstruction)

        # 5b: Pose accuracy (requires ground truth poses)
        if config.metrics.pose_accuracy and recon_result.reconstruction:
            pose_result = compute_pose_accuracy(
                reconstruction=recon_result.reconstruction,
                frame_mapping=aggregated.frame_mapping,
            )

        # 5c: Spatial coverage (requires laser scan)
        if config.metrics.spatial_coverage and recon_result.reconstruction:
            gt_path = ground_truth_path or _find_ground_truth(
                data_dir, config.visits[0].session.location.value
            )
            if gt_path and gt_path.exists():
                import numpy as np
                points = extract_points_from_reconstruction(recon_result.reconstruction)
                if len(points) > 0:
                    coverage_result = compute_spatial_coverage(
                        reconstructed_points=points,
                        ground_truth_path=gt_path,
                        voxel_size_m=config.metrics.coverage_voxel_size_m,
                    )
            else:
                logger.warning("Ground truth laser scan not found - skipping coverage metric")

        timing["evaluation"] = time.time() - t0

        # Reconstruction stats
        recon_stats = {
            "num_registered_images": recon_result.num_registered_images,
            "num_points3d": recon_result.num_points3d,
            "total_input_frames": aggregated.total_frames,
            "registration_rate": recon_result.num_registered_images / aggregated.total_frames if aggregated.total_frames > 0 else 0,
            "mean_reprojection_error": recon_result.mean_reprojection_error,
            "reconstruction_time_seconds": recon_result.elapsed_seconds,
        }

        # Stage 6: Report
        t0 = time.time()
        logger.info("")
        logger.info("STAGE 6/6: Generating reports")
        logger.info("-" * 40)

        results = ExperimentResults(
            config=config,
            coverage=coverage_result,
            pose_accuracy=pose_result,
            reprojection=reproj_result,
            reconstruction_stats=recon_stats,
            timing=timing,
            output_dir=experiment_dir,
        )

        save_results_json(results, experiment_dir / "results.json")
        generate_markdown_report(results, experiment_dir / "report.md")

        timing["reporting"] = time.time() - t0

        # Summary
        total_time = sum(timing.values())
        logger.info("")
        logger.info("=" * 60)
        logger.info("EXPERIMENT COMPLETE")
        logger.info("=" * 60)
        logger.info(f"Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
        logger.info(f"Registered: {recon_stats['num_registered_images']}/{aggregated.total_frames} images ({recon_stats['registration_rate']:.1%})")
        logger.info(f"3D Points: {recon_stats['num_points3d']:,}")

        if coverage_result:
            logger.info(f"Coverage: {coverage_result.coverage_ratio:.1%}")
        if pose_result and pose_result.num_evaluated > 0:
            logger.info(f"Pose accuracy: {pose_result.translation_error_median_m*100:.1f}cm median translation")
        if reproj_result:
            logger.info(f"Reprojection: {reproj_result.mean_error_px:.3f}px mean")

        logger.info("")
        logger.info(f"Results: {experiment_dir / 'results.json'}")
        logger.info(f"Report: {experiment_dir / 'report.md'}")

        return ExecutorResult(
            success=True,
            output_path=experiment_dir,
            results=results,
        )

    except Exception as e:
        import traceback
        logger.error(f"Experiment failed: {e}")
        traceback.print_exc()

        # Save partial timing
        timing_file = experiment_dir / "timing_partial.json"
        timing_file.write_text(json.dumps(timing, indent=2))

        return ExecutorResult(
            success=False,
            output_path=experiment_dir,
            results=None,
            error_message=str(e),
        )


def _find_ground_truth(data_dir: Path, location: str) -> Path | None:
    """Auto-detect ground truth point cloud path.

    Searches common locations in LaMAR directory structure.
    LaMAR uses COLMAP reference reconstructions as ground truth.

    Args:
        data_dir: Root data directory (e.g., datasets/lamar/benchmark)
        location: Location name (CAB, HGE, LIN)

    Returns:
        Path to ground truth file if found, None otherwise
    """
    location_dir = data_dir / location

    # LaMAR structure: benchmark and colmap are siblings
    # datasets/lamar/benchmark/HGE/... and datasets/lamar/colmap/HGE/...
    parent_dir = data_dir.parent  # datasets/lamar
    colmap_dir = parent_dir / "colmap" / location

    # Common locations for ground truth point clouds
    candidates = [
        # In colmap folder (reference reconstruction)
        colmap_dir / "points3D.ply",
        colmap_dir / "points3D.bin",
        colmap_dir / "sparse" / "points3D.ply",
        colmap_dir / "sparse" / "0" / "points3D.ply",
        # In benchmark folder
        location_dir / "laser_scan.ply",
        location_dir / "ground_truth.ply",
        location_dir / "reference.ply",
        # Nested in sessions
        location_dir / "sessions" / "map" / "laser_scan.ply",
    ]

    for path in candidates:
        if path.exists():
            logger.info(f"Found ground truth: {path}")
            return path

    # Search for any PLY file that might be a ground truth
    search_dirs = [location_dir, colmap_dir]
    for search_dir in search_dirs:
        if search_dir.exists():
            for ply_file in search_dir.rglob("*.ply"):
                name_lower = ply_file.name.lower()
                if any(kw in name_lower for kw in ["laser", "scan", "reference", "ground", "points3d"]):
                    logger.info(f"Found ground truth (search): {ply_file}")
                    return ply_file

    logger.warning(f"No ground truth point cloud found for {location}")
    return None


if __name__ == "__main__":
    """Validation: Test executor components."""
    import sys
    import tempfile

    all_validation_failures = []
    total_tests = 0

    # Test 1: ExecutorResult dataclass
    total_tests += 1
    try:
        result = ExecutorResult(
            success=True,
            output_path=Path("/fake/output"),
            results=None,
        )
        if not result.success:
            all_validation_failures.append("Test 1: success should be True")
    except Exception as e:
        all_validation_failures.append(f"Test 1: ExecutorResult creation failed: {e}")

    # Test 2: ExecutorResult with error
    total_tests += 1
    try:
        result = ExecutorResult(
            success=False,
            output_path=Path("/fake/output"),
            results=None,
            error_message="Test error",
        )
        if result.success:
            all_validation_failures.append("Test 2: success should be False")
        if result.error_message != "Test error":
            all_validation_failures.append("Test 2: error_message mismatch")
    except Exception as e:
        all_validation_failures.append(f"Test 2: ExecutorResult with error failed: {e}")

    # Test 3: Ground truth finder with temp directory
    total_tests += 1
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            location_dir = tmpdir / "CAB"
            location_dir.mkdir()

            # No laser scan - should return None
            result = _find_ground_truth(tmpdir, "CAB")
            if result is not None:
                all_validation_failures.append("Test 3: Should return None when no laser scan exists")

            # Create a laser scan file
            laser_file = location_dir / "laser_scan.ply"
            laser_file.write_text("fake ply data")

            result = _find_ground_truth(tmpdir, "CAB")
            if result != laser_file:
                all_validation_failures.append(f"Test 3: Should find {laser_file}, got {result}")
    except Exception as e:
        all_validation_failures.append(f"Test 3: Ground truth finder failed: {e}")

    # Final result
    if all_validation_failures:
        print(f"VALIDATION FAILED - {len(all_validation_failures)} of {total_tests} tests failed:")
        for failure in all_validation_failures:
            print(f"  - {failure}")
        sys.exit(1)
    else:
        print(f"VALIDATION PASSED - All {total_tests} tests produced expected results")
        print("Note: Full pipeline tests require LaMAR data and COLMAP installation")
        sys.exit(0)
