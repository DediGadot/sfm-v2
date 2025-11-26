"""Configuration models for SfM benchmarking experiments.

This module defines Pydantic models for experiment configuration,
including session references, sampling parameters, reconstruction
settings, and metrics selection.

Documentation:
    - Pydantic: https://docs.pydantic.dev/latest/
    - COLMAP: https://colmap.github.io/cli.html

Sample input:
    config = ExperimentConfig(
        name="cab_2visits_5fps",
        visits=[
            VisitConfig(
                session=SessionRef(location=Location.CAB, session_id="map"),
                sampling=SamplingConfig(fps_target=5.0)
            ),
            VisitConfig(
                session=SessionRef(location=Location.CAB, session_id="query_phone"),
                sampling=SamplingConfig(fps_target=5.0)
            ),
        ]
    )

Expected output:
    ExperimentConfig with validated fields, experiment_id() returns unique hash
"""

from __future__ import annotations

import hashlib
import json
from enum import Enum
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field, model_validator


class Location(str, Enum):
    """LaMAR dataset locations."""

    CAB = "CAB"
    HGE = "HGE"
    LIN = "LIN"


class SamplingConfig(BaseModel):
    """Configuration for frame subsampling.

    Exactly one of fps_target or skip_frames must be specified.

    Attributes:
        fps_target: Target frames per second (e.g., 5.0 for 5 FPS)
        skip_frames: Keep every Nth frame (e.g., 2 keeps every other frame)
    """

    fps_target: Annotated[float | None, Field(gt=0)] = None
    skip_frames: Annotated[int | None, Field(ge=1)] = None

    @model_validator(mode="after")
    def validate_exactly_one(self) -> SamplingConfig:
        """Ensure exactly one sampling method is specified."""
        if self.fps_target is None and self.skip_frames is None:
            raise ValueError("Must specify either fps_target or skip_frames")
        if self.fps_target is not None and self.skip_frames is not None:
            raise ValueError("Cannot specify both fps_target and skip_frames")
        return self


class SessionRef(BaseModel):
    """Reference to a LaMAR session.

    Attributes:
        location: LaMAR location (CAB, HGE, or LIN)
        session_id: Session identifier (e.g., "map", "query_phone")
    """

    location: Location
    session_id: str


class VisitConfig(BaseModel):
    """Configuration for a single visit in an experiment.

    A visit represents one session's worth of frames to include
    in the reconstruction.

    Attributes:
        session: Reference to the LaMAR session
        sampling: Optional sampling config (None = use all frames)
    """

    session: SessionRef
    sampling: SamplingConfig | None = None


class ReconstructConfig(BaseModel):
    """COLMAP reconstruction settings.

    Attributes:
        matcher: Feature matching strategy
        sequential_overlap: Frames to match forward/backward for sequential matcher
        loop_detection: Enable loop closure detection
        use_gpu: Use GPU for feature extraction/matching (False for CPU-only)
        min_num_matches: Minimum matches to consider image pair valid
    """

    matcher: Annotated[str, Field(pattern=r"^(sequential|exhaustive|vocab_tree)$")] = "sequential"
    sequential_overlap: Annotated[int, Field(ge=1, le=100)] = 10
    loop_detection: bool = True
    use_gpu: bool = False
    min_num_matches: Annotated[int, Field(ge=1)] = 15


class MetricsConfig(BaseModel):
    """Configuration for which metrics to compute.

    Attributes:
        spatial_coverage: Compute coverage vs ground truth laser scan
        pose_accuracy: Compute pose error vs ground truth trajectories
        reprojection_error: Compute internal reprojection error
        coverage_voxel_size_m: Voxel size in meters for coverage computation
    """

    spatial_coverage: bool = True
    pose_accuracy: bool = True
    reprojection_error: bool = True
    coverage_voxel_size_m: Annotated[float, Field(gt=0, le=1.0)] = 0.1


class ExperimentConfig(BaseModel):
    """Complete experiment configuration.

    Attributes:
        name: Human-readable experiment name
        description: Optional description of the experiment
        visits: List of visits to include (1 or more)
        reconstruct: COLMAP reconstruction settings
        metrics: Which metrics to compute
    """

    name: Annotated[str, Field(min_length=1, max_length=100)]
    description: str = ""
    visits: Annotated[list[VisitConfig], Field(min_length=1)]
    reconstruct: ReconstructConfig = ReconstructConfig()
    metrics: MetricsConfig = MetricsConfig()

    def experiment_id(self) -> str:
        """Generate unique experiment ID from config hash.

        Returns:
            String in format "{name}_{hash8}" where hash8 is first 8 chars
            of SHA256 hash of the config JSON.
        """
        # Normalize name for filesystem
        safe_name = self.name.lower().replace(" ", "_").replace("-", "_")
        safe_name = "".join(c for c in safe_name if c.isalnum() or c == "_")

        # Hash the full config for uniqueness
        config_json = self.model_dump_json(exclude={"name", "description"})
        config_hash = hashlib.sha256(config_json.encode()).hexdigest()[:8]

        return f"{safe_name}_{config_hash}"

    def summary(self) -> str:
        """Generate human-readable summary of the config.

        Returns:
            Multi-line string summarizing key parameters.
        """
        lines = [
            f"Experiment: {self.name}",
            f"  Location: {self.visits[0].session.location.value}",
            f"  Visits: {len(self.visits)}",
            f"  Sessions: {', '.join(v.session.session_id for v in self.visits)}",
        ]

        # FPS info
        sampling = self.visits[0].sampling
        if sampling:
            if sampling.fps_target:
                lines.append(f"  Target FPS: {sampling.fps_target}")
            elif sampling.skip_frames:
                lines.append(f"  Skip frames: {sampling.skip_frames}")
        else:
            lines.append("  Sampling: Full framerate")

        lines.append(f"  Matcher: {self.reconstruct.matcher}")
        lines.append(f"  Loop detection: {self.reconstruct.loop_detection}")

        return "\n".join(lines)


def load_config(path: Path) -> ExperimentConfig:
    """Load experiment config from JSON file.

    Args:
        path: Path to JSON config file

    Returns:
        Validated ExperimentConfig
    """
    with open(path) as f:
        data = json.load(f)
    return ExperimentConfig.model_validate(data)


def load_batch_config(path: Path) -> list[ExperimentConfig]:
    """Load multiple experiment configs from YAML file.

    Args:
        path: Path to YAML config file with 'experiments' key

    Returns:
        List of validated ExperimentConfig objects
    """
    import yaml

    with open(path) as f:
        data = yaml.safe_load(f)

    if "experiments" not in data:
        raise ValueError("YAML file must have 'experiments' key")

    return [ExperimentConfig.model_validate(exp) for exp in data["experiments"]]


if __name__ == "__main__":
    """Validation: Test config creation and serialization."""
    import sys

    all_validation_failures = []
    total_tests = 0

    # Test 1: Basic config creation
    total_tests += 1
    try:
        config = ExperimentConfig(
            name="test_experiment",
            visits=[
                VisitConfig(
                    session=SessionRef(location=Location.CAB, session_id="map"),
                    sampling=SamplingConfig(fps_target=5.0),
                )
            ],
        )
        if config.name != "test_experiment":
            all_validation_failures.append(
                f"Test 1: Expected name 'test_experiment', got '{config.name}'"
            )
        if len(config.visits) != 1:
            all_validation_failures.append(
                f"Test 1: Expected 1 visit, got {len(config.visits)}"
            )
    except Exception as e:
        all_validation_failures.append(f"Test 1: Basic config creation failed: {e}")

    # Test 2: experiment_id generation
    total_tests += 1
    try:
        exp_id = config.experiment_id()
        if not exp_id.startswith("test_experiment_"):
            all_validation_failures.append(
                f"Test 2: experiment_id should start with 'test_experiment_', got '{exp_id}'"
            )
        if len(exp_id.split("_")[-1]) != 8:
            all_validation_failures.append(f"Test 2: Hash should be 8 chars, got '{exp_id}'")
    except Exception as e:
        all_validation_failures.append(f"Test 2: experiment_id generation failed: {e}")

    # Test 3: SamplingConfig validation - must specify one
    total_tests += 1
    try:
        SamplingConfig()
        all_validation_failures.append(
            "Test 3: SamplingConfig() should fail without fps_target or skip_frames"
        )
    except ValueError:
        pass  # Expected
    except Exception as e:
        all_validation_failures.append(f"Test 3: Unexpected error type: {e}")

    # Test 4: SamplingConfig validation - cannot specify both
    total_tests += 1
    try:
        SamplingConfig(fps_target=5.0, skip_frames=2)
        all_validation_failures.append(
            "Test 4: SamplingConfig should fail with both fps_target and skip_frames"
        )
    except ValueError:
        pass  # Expected
    except Exception as e:
        all_validation_failures.append(f"Test 4: Unexpected error type: {e}")

    # Test 5: Multi-visit config
    total_tests += 1
    try:
        multi_config = ExperimentConfig(
            name="multi_visit_test",
            visits=[
                VisitConfig(
                    session=SessionRef(location=Location.CAB, session_id="map"),
                    sampling=SamplingConfig(fps_target=10.0),
                ),
                VisitConfig(
                    session=SessionRef(location=Location.CAB, session_id="query_phone"),
                    sampling=SamplingConfig(fps_target=10.0),
                ),
            ],
        )
        if len(multi_config.visits) != 2:
            all_validation_failures.append(
                f"Test 5: Expected 2 visits, got {len(multi_config.visits)}"
            )
    except Exception as e:
        all_validation_failures.append(f"Test 5: Multi-visit config failed: {e}")

    # Test 6: JSON serialization round-trip
    total_tests += 1
    try:
        json_str = config.model_dump_json()
        reloaded = ExperimentConfig.model_validate_json(json_str)
        if reloaded.name != config.name:
            all_validation_failures.append(
                f"Test 6: Round-trip failed, names don't match"
            )
    except Exception as e:
        all_validation_failures.append(f"Test 6: JSON round-trip failed: {e}")

    # Test 7: Config summary
    total_tests += 1
    try:
        summary = config.summary()
        if "test_experiment" not in summary:
            all_validation_failures.append(f"Test 7: Summary missing experiment name")
        if "CAB" not in summary:
            all_validation_failures.append(f"Test 7: Summary missing location")
    except Exception as e:
        all_validation_failures.append(f"Test 7: Summary generation failed: {e}")

    # Final result
    if all_validation_failures:
        print(f"VALIDATION FAILED - {len(all_validation_failures)} of {total_tests} tests failed:")
        for failure in all_validation_failures:
            print(f"  - {failure}")
        sys.exit(1)
    else:
        print(f"VALIDATION PASSED - All {total_tests} tests produced expected results")
        sys.exit(0)
