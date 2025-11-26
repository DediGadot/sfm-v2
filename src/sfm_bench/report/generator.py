"""Report generation for experiment results.

This module provides functions to generate JSON and Markdown reports
from experiment results.

Documentation:
    - Python JSON: https://docs.python.org/3/library/json.html

Sample input:
    save_results_json(results, output_path)
    generate_markdown_report(results, output_path)

Expected output:
    results.json with all metrics, report.md with formatted tables
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from loguru import logger

from sfm_bench.config import ExperimentConfig
from sfm_bench.evaluate.coverage import CoverageResult
from sfm_bench.evaluate.pose_accuracy import PoseAccuracyResult
from sfm_bench.evaluate.reprojection import ReprojectionResult


@dataclass
class ExperimentResults:
    """Complete results from an experiment.

    Attributes:
        config: Experiment configuration
        coverage: Spatial coverage results (optional)
        pose_accuracy: Pose accuracy results (optional)
        reprojection: Reprojection error results (optional)
        reconstruction_stats: Dictionary of reconstruction statistics
        timing: Dictionary of stage timings
        output_dir: Path to experiment output directory
    """

    config: ExperimentConfig
    coverage: CoverageResult | None
    pose_accuracy: PoseAccuracyResult | None
    reprojection: ReprojectionResult | None
    reconstruction_stats: dict
    timing: dict
    output_dir: Path


def save_results_json(results: ExperimentResults, output_path: Path) -> None:
    """Save all results as JSON for external analysis.

    Args:
        results: Complete experiment results
        output_path: Path to output JSON file
    """
    data = {
        "experiment": {
            "name": results.config.name,
            "description": results.config.description,
            "id": results.config.experiment_id(),
            "timestamp": datetime.now().isoformat(),
        },
        "config": results.config.model_dump(),
        "reconstruction": results.reconstruction_stats,
        "metrics": {
            "coverage": _dataclass_to_dict(results.coverage) if results.coverage else None,
            "pose_accuracy": _dataclass_to_dict(results.pose_accuracy) if results.pose_accuracy else None,
            "reprojection": _dataclass_to_dict(results.reprojection) if results.reprojection else None,
        },
        "timing": results.timing,
        "output_dir": str(results.output_dir),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=2, default=str))
    logger.info(f"Results saved to {output_path}")


def generate_markdown_report(results: ExperimentResults, output_path: Path) -> None:
    """Generate human-readable Markdown report.

    Args:
        results: Complete experiment results
        output_path: Path to output Markdown file
    """
    lines = [
        f"# Experiment: {results.config.name}",
        "",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"**Experiment ID:** `{results.config.experiment_id()}`",
        "",
    ]

    if results.config.description:
        lines.extend([f"> {results.config.description}", ""])

    # Configuration summary
    lines.extend(_generate_config_section(results.config))

    # Reconstruction stats
    lines.extend(_generate_reconstruction_section(results.reconstruction_stats))

    # Metrics sections
    if results.coverage:
        lines.extend(_generate_coverage_section(results.coverage))

    if results.pose_accuracy:
        lines.extend(_generate_pose_section(results.pose_accuracy))

    if results.reprojection:
        lines.extend(_generate_reprojection_section(results.reprojection))

    # Timing section
    lines.extend(_generate_timing_section(results.timing))

    # Footer
    lines.extend([
        "",
        "---",
        f"*Output directory: `{results.output_dir}`*",
    ])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines))
    logger.info(f"Report saved to {output_path}")


def _generate_config_section(config: ExperimentConfig) -> list[str]:
    """Generate configuration section of report."""
    lines = [
        "## Configuration",
        "",
        "| Parameter | Value |",
        "|-----------|-------|",
        f"| Location | {config.visits[0].session.location.value} |",
        f"| Visits | {len(config.visits)} |",
        f"| Sessions | {', '.join(v.session.session_id for v in config.visits)} |",
    ]

    # FPS info
    sampling = config.visits[0].sampling
    if sampling:
        if sampling.fps_target:
            lines.append(f"| Target FPS | {sampling.fps_target} |")
        elif sampling.skip_frames:
            lines.append(f"| Skip Frames | every {sampling.skip_frames} |")
    else:
        lines.append("| Sampling | Full framerate |")

    lines.extend([
        f"| Matcher | {config.reconstruct.matcher} |",
        f"| Sequential Overlap | {config.reconstruct.sequential_overlap} |",
        f"| Loop Detection | {'Yes' if config.reconstruct.loop_detection else 'No'} |",
        f"| Voxel Size | {config.metrics.coverage_voxel_size_m * 100:.0f} cm |",
        "",
    ])

    return lines


def _generate_reconstruction_section(stats: dict) -> list[str]:
    """Generate reconstruction stats section of report."""
    lines = [
        "## Reconstruction Results",
        "",
        "| Metric | Value |",
        "|--------|-------|",
    ]

    num_images = stats.get('num_registered_images', 'N/A')
    num_points = stats.get('num_points3d', 'N/A')
    reg_rate = stats.get('registration_rate', None)

    lines.append(f"| Registered Images | {num_images} |")
    lines.append(f"| 3D Points | {num_points:,} |" if isinstance(num_points, int) else f"| 3D Points | {num_points} |")

    if reg_rate is not None:
        lines.append(f"| Registration Rate | {reg_rate:.1%} |")

    if 'mean_reprojection_error' in stats:
        lines.append(f"| Mean Reproj. Error | {stats['mean_reprojection_error']:.3f} px |")

    lines.append("")
    return lines


def _generate_coverage_section(coverage: CoverageResult) -> list[str]:
    """Generate coverage metrics section of report."""
    return [
        "## Spatial Coverage",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| **Coverage Ratio** | **{coverage.coverage_ratio:.1%}** |",
        f"| Voxel Size | {coverage.voxel_size_m * 100:.0f} cm |",
        f"| Reconstructed Voxels | {coverage.reconstructed_voxels:,} |",
        f"| Ground Truth Voxels | {coverage.ground_truth_voxels:,} |",
        f"| Reconstructed Volume | {coverage.reconstructed_volume_m3:.1f} m³ |",
        f"| Ground Truth Volume | {coverage.ground_truth_volume_m3:.1f} m³ |",
        "",
    ]


def _generate_pose_section(pose: PoseAccuracyResult) -> list[str]:
    """Generate pose accuracy section of report."""
    lines = [
        "## Pose Accuracy",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Evaluated Images | {pose.num_evaluated} / {pose.num_total} |",
    ]

    # Handle NaN values gracefully
    import math

    if not math.isnan(pose.translation_error_median_m):
        lines.extend([
            f"| **Translation Error (median)** | **{pose.translation_error_median_m * 100:.1f} cm** |",
            f"| Translation Error (mean) | {pose.translation_error_mean_m * 100:.1f} cm |",
            f"| Translation Error (std) | {pose.translation_error_std_m * 100:.1f} cm |",
        ])
    else:
        lines.append("| Translation Error | N/A (insufficient GT data) |")

    if not math.isnan(pose.rotation_error_median_deg):
        lines.extend([
            f"| **Rotation Error (median)** | **{pose.rotation_error_median_deg:.2f}°** |",
            f"| Rotation Error (mean) | {pose.rotation_error_mean_deg:.2f}° |",
            f"| Rotation Error (std) | {pose.rotation_error_std_deg:.2f}° |",
        ])
    else:
        lines.append("| Rotation Error | N/A (insufficient GT data) |")

    lines.append("")
    return lines


def _generate_reprojection_section(reproj: ReprojectionResult) -> list[str]:
    """Generate reprojection error section of report."""
    return [
        "## Reprojection Error",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| **Mean Error** | **{reproj.mean_error_px:.3f} px** |",
        f"| Median Error | {reproj.median_error_px:.3f} px |",
        f"| Std Error | {reproj.std_error_px:.3f} px |",
        f"| Max Error | {reproj.max_error_px:.3f} px |",
        f"| Total Observations | {reproj.num_observations:,} |",
        f"| 3D Points | {reproj.num_points3d:,} |",
        "",
    ]


def _generate_timing_section(timing: dict) -> list[str]:
    """Generate timing section of report."""
    lines = [
        "## Timing",
        "",
        "| Stage | Duration |",
        "|-------|----------|",
    ]

    total = 0
    for stage, seconds in timing.items():
        if isinstance(seconds, (int, float)):
            total += seconds
            if seconds >= 60:
                lines.append(f"| {stage.title()} | {seconds/60:.1f} min |")
            else:
                lines.append(f"| {stage.title()} | {seconds:.1f} s |")

    if total >= 60:
        lines.append(f"| **Total** | **{total/60:.1f} min** |")
    else:
        lines.append(f"| **Total** | **{total:.1f} s** |")

    lines.append("")
    return lines


def _dataclass_to_dict(obj: Any) -> dict | None:
    """Convert dataclass to dict, handling nested structures."""
    if obj is None:
        return None

    if hasattr(obj, "__dataclass_fields__"):
        result = {}
        for key, value in obj.__dict__.items():
            # Skip large per-image lists in JSON for brevity
            if key == 'per_image_errors':
                result[key] = f"[{len(value)} entries]" if value else []
            else:
                result[key] = _dataclass_to_dict(value)
        return result
    elif isinstance(obj, list):
        return [_dataclass_to_dict(i) for i in obj]
    elif isinstance(obj, Path):
        return str(obj)
    elif isinstance(obj, (int, float, str, bool, type(None))):
        return obj

    return str(obj)


if __name__ == "__main__":
    """Validation: Test report generation."""
    import sys
    import tempfile

    all_validation_failures = []
    total_tests = 0

    # Create mock results
    from sfm_bench.config import (
        ExperimentConfig, VisitConfig, SessionRef, Location, SamplingConfig
    )

    mock_config = ExperimentConfig(
        name="test_experiment",
        description="Test description",
        visits=[
            VisitConfig(
                session=SessionRef(location=Location.CAB, session_id="map"),
                sampling=SamplingConfig(fps_target=5.0),
            ),
        ],
    )

    mock_coverage = CoverageResult(
        voxel_size_m=0.1,
        reconstructed_voxels=1000,
        ground_truth_voxels=1500,
        coverage_ratio=0.667,
        reconstructed_volume_m3=1.0,
        ground_truth_volume_m3=1.5,
    )

    mock_pose = PoseAccuracyResult(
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

    mock_reproj = ReprojectionResult(
        mean_error_px=0.5,
        median_error_px=0.4,
        std_error_px=0.2,
        max_error_px=2.0,
        num_observations=10000,
        num_points3d=5000,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir)

        mock_results = ExperimentResults(
            config=mock_config,
            coverage=mock_coverage,
            pose_accuracy=mock_pose,
            reprojection=mock_reproj,
            reconstruction_stats={
                "num_registered_images": 100,
                "num_points3d": 5000,
                "registration_rate": 0.9,
            },
            timing={"ingest": 1.0, "reconstruction": 60.0, "evaluation": 5.0},
            output_dir=output_dir,
        )

        # Test 1: Save JSON
        total_tests += 1
        try:
            json_path = output_dir / "results.json"
            save_results_json(mock_results, json_path)
            if not json_path.exists():
                all_validation_failures.append("Test 1: results.json not created")
            else:
                with open(json_path) as f:
                    data = json.load(f)
                if data["experiment"]["name"] != "test_experiment":
                    all_validation_failures.append("Test 1: name mismatch in JSON")
        except Exception as e:
            all_validation_failures.append(f"Test 1: JSON save failed: {e}")

        # Test 2: Generate Markdown
        total_tests += 1
        try:
            md_path = output_dir / "report.md"
            generate_markdown_report(mock_results, md_path)
            if not md_path.exists():
                all_validation_failures.append("Test 2: report.md not created")
            else:
                content = md_path.read_text()
                if "test_experiment" not in content:
                    all_validation_failures.append("Test 2: name not in report")
                if "66.7%" not in content:
                    all_validation_failures.append("Test 2: coverage ratio not in report")
        except Exception as e:
            all_validation_failures.append(f"Test 2: Markdown generation failed: {e}")

        # Test 3: JSON contains all metrics
        total_tests += 1
        try:
            with open(json_path) as f:
                data = json.load(f)
            if data["metrics"]["coverage"] is None:
                all_validation_failures.append("Test 3: coverage missing from JSON")
            if data["metrics"]["pose_accuracy"] is None:
                all_validation_failures.append("Test 3: pose_accuracy missing from JSON")
            if data["metrics"]["reprojection"] is None:
                all_validation_failures.append("Test 3: reprojection missing from JSON")
        except Exception as e:
            all_validation_failures.append(f"Test 3: JSON metrics check failed: {e}")

        # Test 4: Markdown contains all sections
        total_tests += 1
        try:
            content = md_path.read_text()
            required_sections = [
                "## Configuration",
                "## Reconstruction Results",
                "## Spatial Coverage",
                "## Pose Accuracy",
                "## Reprojection Error",
                "## Timing",
            ]
            for section in required_sections:
                if section not in content:
                    all_validation_failures.append(f"Test 4: Missing section '{section}'")
        except Exception as e:
            all_validation_failures.append(f"Test 4: Section check failed: {e}")

    # Final result
    if all_validation_failures:
        print(f"VALIDATION FAILED - {len(all_validation_failures)} of {total_tests} tests failed:")
        for failure in all_validation_failures:
            print(f"  - {failure}")
        sys.exit(1)
    else:
        print(f"VALIDATION PASSED - All {total_tests} tests produced expected results")
        sys.exit(0)
