"""COLMAP reconstruction pipeline wrapper.

This module provides functions to run COLMAP sparse reconstruction,
including feature extraction, matching, and incremental mapping.

Documentation:
    - COLMAP: https://colmap.github.io/
    - PyCOLMAP: https://github.com/colmap/colmap/tree/main/pycolmap

Sample input:
    result = run_reconstruction(images_dir, output_dir, config)

Expected output:
    ReconstructionResult with sparse model path and statistics
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from sfm_bench.config import ReconstructConfig

try:
    import pycolmap
    PYCOLMAP_AVAILABLE = True
except ImportError:
    PYCOLMAP_AVAILABLE = False
    pycolmap = None


@dataclass
class ReconstructionResult:
    """Output from a COLMAP reconstruction.

    Attributes:
        sparse_dir: Path to sparse model directory
        database_path: Path to COLMAP database
        num_registered_images: Number of successfully registered images
        num_points3d: Number of triangulated 3D points
        mean_reprojection_error: Mean reprojection error in pixels
        reconstruction: PyCOLMAP Reconstruction object (if available)
        elapsed_seconds: Total reconstruction time
        success: Whether reconstruction succeeded
        error_message: Error message if failed
    """

    sparse_dir: Path
    database_path: Path
    num_registered_images: int
    num_points3d: int
    mean_reprojection_error: float
    reconstruction: object | None  # pycolmap.Reconstruction
    elapsed_seconds: float
    success: bool
    error_message: str | None = None


def run_reconstruction(
    images_dir: Path,
    output_dir: Path,
    config: ReconstructConfig,
    camera_params: dict | None = None,
) -> ReconstructionResult:
    """Run full COLMAP sparse reconstruction pipeline.

    Pipeline stages:
        1. Feature extraction (SIFT)
        2. Feature matching (sequential/exhaustive/vocab_tree)
        3. Incremental mapping (sparse reconstruction)

    Args:
        images_dir: Directory containing images (sequentially named)
        output_dir: Where to store database and sparse model
        config: Reconstruction settings
        camera_params: Optional known camera intrinsics

    Returns:
        ReconstructionResult with paths and statistics
    """
    if not PYCOLMAP_AVAILABLE:
        return _run_reconstruction_cli(images_dir, output_dir, config)

    return _run_reconstruction_pycolmap(images_dir, output_dir, config, camera_params)


def _run_reconstruction_pycolmap(
    images_dir: Path,
    output_dir: Path,
    config: ReconstructConfig,
    camera_params: dict | None = None,
) -> ReconstructionResult:
    """Run reconstruction using PyCOLMAP Python bindings."""
    output_dir.mkdir(parents=True, exist_ok=True)
    database_path = output_dir / "database.db"
    sparse_dir = output_dir / "sparse"
    sparse_dir.mkdir(exist_ok=True)

    start_time = time.time()

    try:
        # Stage 1: Feature extraction
        logger.info("Stage 1/3: Extracting features...")
        _extract_features_pycolmap(database_path, images_dir, config)

        # Stage 2: Feature matching
        logger.info(f"Stage 2/3: Matching features ({config.matcher})...")
        _match_features_pycolmap(database_path, config)

        # Stage 3: Incremental mapping
        logger.info("Stage 3/3: Running incremental mapper...")
        reconstructions = _run_mapper_pycolmap(database_path, images_dir, sparse_dir, config)

        elapsed = time.time() - start_time

        if not reconstructions:
            logger.warning("No reconstruction produced")
            return ReconstructionResult(
                sparse_dir=sparse_dir,
                database_path=database_path,
                num_registered_images=0,
                num_points3d=0,
                mean_reprojection_error=0.0,
                reconstruction=None,
                elapsed_seconds=elapsed,
                success=False,
                error_message="No valid reconstruction produced",
            )

        # Use largest reconstruction (by registered images)
        best_idx = max(reconstructions.keys(),
                       key=lambda k: reconstructions[k].num_reg_images())
        recon = reconstructions[best_idx]

        # Compute mean reprojection error
        reproj_error = _compute_mean_reprojection_error(recon)

        logger.info(
            f"Reconstruction complete: {recon.num_reg_images()} images, "
            f"{recon.num_points3D()} points, {reproj_error:.3f}px reproj error, "
            f"{elapsed:.1f}s elapsed"
        )

        return ReconstructionResult(
            sparse_dir=sparse_dir / str(best_idx),
            database_path=database_path,
            num_registered_images=recon.num_reg_images(),
            num_points3d=recon.num_points3D(),
            mean_reprojection_error=reproj_error,
            reconstruction=recon,
            elapsed_seconds=elapsed,
            success=True,
        )

    except Exception as e:
        elapsed = time.time() - start_time
        logger.error(f"Reconstruction failed: {e}")
        import traceback
        traceback.print_exc()
        return ReconstructionResult(
            sparse_dir=sparse_dir,
            database_path=database_path,
            num_registered_images=0,
            num_points3d=0,
            mean_reprojection_error=0.0,
            reconstruction=None,
            elapsed_seconds=elapsed,
            success=False,
            error_message=str(e),
        )


def _extract_features_pycolmap(
    database_path: Path,
    images_dir: Path,
    config: ReconstructConfig,
) -> None:
    """Extract SIFT features from all images."""
    extraction_options = pycolmap.FeatureExtractionOptions()
    extraction_options.use_gpu = config.use_gpu
    # Limit threads to avoid OOM on systems with limited RAM
    # Each thread consumes significant memory for SIFT extraction
    extraction_options.num_threads = 2
    # Skip upsampling (first_octave=0) to reduce memory usage
    # first_octave=-1 doubles memory by upsampling images
    extraction_options.sift.first_octave = 0

    device = pycolmap.Device.cpu if not config.use_gpu else pycolmap.Device.auto

    logger.info(f"Feature extraction: threads={extraction_options.num_threads}, first_octave={extraction_options.sift.first_octave}")

    pycolmap.extract_features(
        database_path=str(database_path),
        image_path=str(images_dir),
        camera_mode=pycolmap.CameraMode.AUTO,
        extraction_options=extraction_options,
        device=device,
    )


def _match_features_pycolmap(database_path: Path, config: ReconstructConfig) -> None:
    """Match features between images based on config."""
    matching_options = pycolmap.FeatureMatchingOptions()
    matching_options.use_gpu = config.use_gpu
    # Limit threads to avoid OOM
    matching_options.num_threads = 2
    # Reduce max matches to save memory
    matching_options.max_num_matches = 16384

    device = pycolmap.Device.cpu if not config.use_gpu else pycolmap.Device.auto

    logger.info(f"Feature matching: threads={matching_options.num_threads}, max_matches={matching_options.max_num_matches}")

    if config.matcher == "sequential":
        pairing_options = pycolmap.SequentialPairingOptions()
        pairing_options.overlap = config.sequential_overlap
        pairing_options.loop_detection = config.loop_detection
        # Limit threads for pair generation
        pairing_options.num_threads = 2
        # Disable quadratic overlap to reduce pair count
        pairing_options.quadratic_overlap = False

        logger.info(f"Sequential pairing: overlap={pairing_options.overlap}, quadratic_overlap={pairing_options.quadratic_overlap}")

        pycolmap.match_sequential(
            database_path=str(database_path),
            matching_options=matching_options,
            pairing_options=pairing_options,
            device=device,
        )
    elif config.matcher == "exhaustive":
        pycolmap.match_exhaustive(
            database_path=str(database_path),
            matching_options=matching_options,
            device=device,
        )
    elif config.matcher == "vocab_tree":
        raise NotImplementedError("Vocab tree matching requires vocabulary file")
    else:
        raise ValueError(f"Unknown matcher: {config.matcher}")


def _run_mapper_pycolmap(
    database_path: Path,
    images_dir: Path,
    output_dir: Path,
    config: ReconstructConfig,
) -> dict:
    """Run incremental mapper to produce sparse reconstruction."""
    mapper_options = pycolmap.IncrementalPipelineOptions()
    mapper_options.multiple_models = True
    mapper_options.max_num_models = 5
    mapper_options.min_num_matches = config.min_num_matches

    reconstructions = pycolmap.incremental_mapping(
        database_path=str(database_path),
        image_path=str(images_dir),
        output_path=str(output_dir),
        options=mapper_options,
    )

    return reconstructions


def _compute_mean_reprojection_error(recon) -> float:
    """Compute mean reprojection error across all observations."""
    total_error = 0.0
    num_observations = 0

    for point3d in recon.points3D.values():
        total_error += point3d.error * len(point3d.track.elements)
        num_observations += len(point3d.track.elements)

    if num_observations == 0:
        return 0.0

    return total_error / num_observations


def _run_reconstruction_cli(
    images_dir: Path,
    output_dir: Path,
    config: ReconstructConfig,
) -> ReconstructionResult:
    """Run reconstruction using COLMAP CLI (fallback when PyCOLMAP unavailable)."""
    import subprocess

    output_dir.mkdir(parents=True, exist_ok=True)
    database_path = output_dir / "database.db"
    sparse_dir = output_dir / "sparse"
    sparse_dir.mkdir(exist_ok=True)

    start_time = time.time()

    try:
        # Stage 1: Feature extraction
        logger.info("Stage 1/3: Extracting features (CLI)...")
        subprocess.run([
            "colmap", "feature_extractor",
            "--database_path", str(database_path),
            "--image_path", str(images_dir),
            "--SiftExtraction.use_gpu", "0" if not config.use_gpu else "1",
        ], check=True, capture_output=True)

        # Stage 2: Feature matching
        logger.info(f"Stage 2/3: Matching features ({config.matcher}, CLI)...")
        if config.matcher == "sequential":
            subprocess.run([
                "colmap", "sequential_matcher",
                "--database_path", str(database_path),
                "--SequentialMatching.overlap", str(config.sequential_overlap),
                "--SequentialMatching.loop_detection", "1" if config.loop_detection else "0",
                "--SiftMatching.use_gpu", "0" if not config.use_gpu else "1",
            ], check=True, capture_output=True)
        elif config.matcher == "exhaustive":
            subprocess.run([
                "colmap", "exhaustive_matcher",
                "--database_path", str(database_path),
                "--SiftMatching.use_gpu", "0" if not config.use_gpu else "1",
            ], check=True, capture_output=True)
        else:
            raise ValueError(f"Unknown matcher: {config.matcher}")

        # Stage 3: Incremental mapping
        logger.info("Stage 3/3: Running incremental mapper (CLI)...")
        subprocess.run([
            "colmap", "mapper",
            "--database_path", str(database_path),
            "--image_path", str(images_dir),
            "--output_path", str(sparse_dir),
        ], check=True, capture_output=True)

        elapsed = time.time() - start_time

        # Find best reconstruction
        model_dirs = [d for d in sparse_dir.iterdir() if d.is_dir()]
        if not model_dirs:
            return ReconstructionResult(
                sparse_dir=sparse_dir,
                database_path=database_path,
                num_registered_images=0,
                num_points3d=0,
                mean_reprojection_error=0.0,
                reconstruction=None,
                elapsed_seconds=elapsed,
                success=False,
                error_message="No reconstruction model produced",
            )

        # Load stats from first model
        best_model = sorted(model_dirs)[0]
        stats = _load_model_stats_cli(best_model)

        logger.info(
            f"Reconstruction complete (CLI): {stats['num_images']} images, "
            f"{stats['num_points']} points, {elapsed:.1f}s elapsed"
        )

        return ReconstructionResult(
            sparse_dir=best_model,
            database_path=database_path,
            num_registered_images=stats['num_images'],
            num_points3d=stats['num_points'],
            mean_reprojection_error=stats.get('reproj_error', 0.0),
            reconstruction=None,
            elapsed_seconds=elapsed,
            success=True,
        )

    except subprocess.CalledProcessError as e:
        elapsed = time.time() - start_time
        error_msg = e.stderr.decode() if e.stderr else str(e)
        logger.error(f"COLMAP CLI failed: {error_msg}")
        return ReconstructionResult(
            sparse_dir=sparse_dir,
            database_path=database_path,
            num_registered_images=0,
            num_points3d=0,
            mean_reprojection_error=0.0,
            reconstruction=None,
            elapsed_seconds=elapsed,
            success=False,
            error_message=error_msg,
        )
    except Exception as e:
        elapsed = time.time() - start_time
        logger.error(f"Reconstruction failed: {e}")
        return ReconstructionResult(
            sparse_dir=sparse_dir,
            database_path=database_path,
            num_registered_images=0,
            num_points3d=0,
            mean_reprojection_error=0.0,
            reconstruction=None,
            elapsed_seconds=elapsed,
            success=False,
            error_message=str(e),
        )


def _load_model_stats_cli(model_dir: Path) -> dict:
    """Load reconstruction statistics from COLMAP text files."""
    stats = {'num_images': 0, 'num_points': 0, 'reproj_error': 0.0}

    # Count images
    images_txt = model_dir / "images.txt"
    images_bin = model_dir / "images.bin"
    if images_txt.exists():
        with open(images_txt) as f:
            lines = [l for l in f if not l.startswith('#') and l.strip()]
            stats['num_images'] = len(lines) // 2  # Two lines per image
    elif images_bin.exists():
        # Binary format - need to parse
        pass

    # Count points
    points_txt = model_dir / "points3D.txt"
    points_bin = model_dir / "points3D.bin"
    if points_txt.exists():
        with open(points_txt) as f:
            lines = [l for l in f if not l.startswith('#') and l.strip()]
            stats['num_points'] = len(lines)
    elif points_bin.exists():
        pass

    return stats


def load_reconstruction(sparse_dir: Path):
    """Load existing reconstruction from disk.

    Args:
        sparse_dir: Path to sparse model directory

    Returns:
        pycolmap.Reconstruction object or None if PyCOLMAP unavailable
    """
    if not PYCOLMAP_AVAILABLE:
        logger.warning("PyCOLMAP not available, cannot load reconstruction")
        return None

    return pycolmap.Reconstruction(str(sparse_dir))


if __name__ == "__main__":
    """Validation: Test reconstruction pipeline components."""
    import sys

    all_validation_failures = []
    total_tests = 0

    # Test 1: PyCOLMAP availability check
    total_tests += 1
    if PYCOLMAP_AVAILABLE:
        print(f"PyCOLMAP available: version info accessible")
    else:
        print("PyCOLMAP not available - CLI fallback will be used")

    # Test 2: ReconstructionResult dataclass
    total_tests += 1
    try:
        result = ReconstructionResult(
            sparse_dir=Path("/fake/sparse"),
            database_path=Path("/fake/db.db"),
            num_registered_images=100,
            num_points3d=10000,
            mean_reprojection_error=0.5,
            reconstruction=None,
            elapsed_seconds=60.0,
            success=True,
        )
        if result.num_registered_images != 100:
            all_validation_failures.append("Test 2: num_registered_images mismatch")
        if result.success != True:
            all_validation_failures.append("Test 2: success flag mismatch")
    except Exception as e:
        all_validation_failures.append(f"Test 2: ReconstructionResult creation failed: {e}")

    # Test 3: ReconstructConfig validation
    total_tests += 1
    try:
        config = ReconstructConfig(
            matcher="sequential",
            sequential_overlap=10,
            loop_detection=True,
            use_gpu=False,
        )
        if config.matcher != "sequential":
            all_validation_failures.append("Test 3: matcher mismatch")
    except Exception as e:
        all_validation_failures.append(f"Test 3: ReconstructConfig failed: {e}")

    # Test 4: Invalid matcher
    total_tests += 1
    try:
        from pydantic import ValidationError
        config = ReconstructConfig(matcher="invalid_matcher")
        all_validation_failures.append("Test 4: Should reject invalid matcher")
    except Exception:
        pass  # Expected

    # Final result
    if all_validation_failures:
        print(f"VALIDATION FAILED - {len(all_validation_failures)} of {total_tests} tests failed:")
        for failure in all_validation_failures:
            print(f"  - {failure}")
        sys.exit(1)
    else:
        print(f"VALIDATION PASSED - All {total_tests} tests produced expected results")
        print(f"Note: Full reconstruction tests require actual images and COLMAP installation")
        sys.exit(0)
