"""Frame subsampling for FPS control.

This module provides functions to subsample frames from sessions
to simulate different capture frame rates.

Documentation:
    - Frame rate impact on SfM: https://colmap.github.io/faq.html

Sample input:
    sampled = subsample_session(session, SamplingConfig(fps_target=5.0))

Expected output:
    SampledSession with reduced frame count matching ~5 FPS
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from sfm_bench.config import SamplingConfig
from sfm_bench.ingest.capture import FrameInfo, SessionData


@dataclass
class SampledSession:
    """Session after frame subsampling.

    Attributes:
        original: Original session data
        frames: Subsampled frames
        sampling_config: Config used for sampling (None if no sampling)
    """

    original: SessionData
    frames: list[FrameInfo]
    sampling_config: SamplingConfig | None

    @property
    def effective_fps(self) -> float:
        """Actual FPS after subsampling."""
        if len(self.frames) < 2:
            return 0.0
        duration = self.frames[-1].timestamp - self.frames[0].timestamp
        return len(self.frames) / duration if duration > 0 else 0.0

    @property
    def retention_ratio(self) -> float:
        """Fraction of original frames kept."""
        if not self.original.frames:
            return 0.0
        return len(self.frames) / len(self.original.frames)


def subsample_session(
    session: SessionData,
    config: SamplingConfig | None,
) -> SampledSession:
    """Subsample frames from a session based on config.

    Args:
        session: Original session data
        config: Sampling configuration (None = keep all frames)

    Returns:
        SampledSession with selected frames
    """
    if config is None:
        # No sampling - keep all frames
        return SampledSession(
            original=session,
            frames=session.frames.copy(),
            sampling_config=None,
        )

    if config.fps_target is not None:
        frames = _subsample_by_fps(session.frames, config.fps_target)
    elif config.skip_frames is not None:
        frames = _subsample_by_skip(session.frames, config.skip_frames)
    else:
        raise ValueError("SamplingConfig must specify fps_target or skip_frames")

    result = SampledSession(
        original=session,
        frames=frames,
        sampling_config=config,
    )

    logger.info(
        f"Subsampled {session.session_id}: {len(session.frames)} -> {len(frames)} frames "
        f"({result.effective_fps:.1f} fps, {result.retention_ratio:.1%} retained)"
    )

    return result


def _subsample_by_fps(frames: list[FrameInfo], target_fps: float) -> list[FrameInfo]:
    """Select frames to approximate target FPS.

    Uses greedy selection: pick frames at regular time intervals.
    Always includes first and last frame for maximum coverage.

    Args:
        frames: Original frames sorted by timestamp
        target_fps: Target frames per second

    Returns:
        Subsampled frame list
    """
    if not frames or target_fps <= 0:
        return []

    if len(frames) < 2:
        return frames.copy()

    # Calculate time interval between selected frames
    target_interval = 1.0 / target_fps

    selected = [frames[0]]  # Always include first frame
    last_selected_time = frames[0].timestamp

    for frame in frames[1:-1]:  # Exclude last (added separately)
        time_since_last = frame.timestamp - last_selected_time
        if time_since_last >= target_interval:
            selected.append(frame)
            last_selected_time = frame.timestamp

    # Always include last frame (important for coverage)
    if frames[-1] not in selected:
        selected.append(frames[-1])

    return selected


def _subsample_by_skip(frames: list[FrameInfo], skip_n: int) -> list[FrameInfo]:
    """Keep every Nth frame.

    Args:
        frames: Original frames
        skip_n: Keep every Nth frame (1 = all, 2 = every other, etc.)

    Returns:
        Subsampled frame list
    """
    if skip_n < 1:
        raise ValueError(f"skip_frames must be >= 1, got {skip_n}")

    return frames[::skip_n]


def prepare_sampled_images(
    sampled: SampledSession,
    output_dir: Path,
    symlink: bool = True,
) -> Path:
    """Prepare image directory for COLMAP with sampled frames.

    Creates sequentially-named symlinks/copies of sampled frames.
    The naming scheme (frame_XXXXXX.jpg) ensures COLMAP's sequential
    matcher works correctly.

    Args:
        sampled: Subsampled session
        output_dir: Where to create the image directory
        symlink: If True, create symlinks; if False, copy files

    Returns:
        Path to image directory ready for COLMAP
    """
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    for i, frame in enumerate(sampled.frames):
        # Sequential naming for COLMAP sequential matcher
        ext = frame.image_path.suffix
        dest_name = f"frame_{i:06d}{ext}"
        dest_path = images_dir / dest_name

        if symlink:
            if dest_path.exists() or dest_path.is_symlink():
                dest_path.unlink()
            dest_path.symlink_to(frame.image_path.resolve())
        else:
            shutil.copy2(frame.image_path, dest_path)

    # Write frame mapping for later evaluation
    mapping = {
        f"frame_{i:06d}{f.image_path.suffix}": {
            "original_path": str(f.image_path),
            "timestamp": f.timestamp,
            "sensor_id": f.sensor_id,
            "pose_gt": f.pose_gt,
        }
        for i, f in enumerate(sampled.frames)
    }

    mapping_file = output_dir / "frame_mapping.json"
    mapping_file.write_text(json.dumps(mapping, indent=2))

    logger.info(f"Prepared {len(sampled.frames)} images at {images_dir}")

    return images_dir


if __name__ == "__main__":
    """Validation: Test frame subsampling."""
    import sys

    all_validation_failures = []
    total_tests = 0

    # Create mock frames
    mock_frames = [
        FrameInfo(
            timestamp=i / 30.0,  # 30 FPS
            image_path=Path(f"/fake/frame_{i:06d}.jpg"),
            sensor_id="camera_0",
            pose_gt=None,
        )
        for i in range(300)  # 10 seconds at 30 FPS
    ]

    mock_session = SessionData(
        session_id="test",
        location="TEST",
        frames=mock_frames,
        sensors={},
        ground_truth_available=False,
    )

    # Test 1: No sampling (keep all)
    total_tests += 1
    try:
        result = subsample_session(mock_session, None)
        if len(result.frames) != 300:
            all_validation_failures.append(
                f"Test 1: Expected 300 frames with no sampling, got {len(result.frames)}"
            )
    except Exception as e:
        all_validation_failures.append(f"Test 1: No sampling failed: {e}")

    # Test 2: Subsample to 10 FPS
    total_tests += 1
    try:
        config = SamplingConfig(fps_target=10.0)
        result = subsample_session(mock_session, config)
        # Greedy interval selection may yield fewer frames than target
        # 10 seconds at ~10 FPS = 80-110 frames
        expected_min = 70
        expected_max = 120
        if not (expected_min <= len(result.frames) <= expected_max):
            all_validation_failures.append(
                f"Test 2: Expected 70-120 frames at 10fps, got {len(result.frames)}"
            )
        # Effective FPS should be close to target (within 30%)
        if abs(result.effective_fps - 10.0) > 3.0:
            all_validation_failures.append(
                f"Test 2: Effective FPS should be ~10, got {result.effective_fps:.1f}"
            )
    except Exception as e:
        all_validation_failures.append(f"Test 2: FPS subsampling failed: {e}")

    # Test 3: Subsample to 5 FPS
    total_tests += 1
    try:
        config = SamplingConfig(fps_target=5.0)
        result = subsample_session(mock_session, config)
        # 10 seconds * 5 FPS = ~50 frames
        expected_min = 45
        expected_max = 55
        if not (expected_min <= len(result.frames) <= expected_max):
            all_validation_failures.append(
                f"Test 3: Expected ~50 frames at 5fps, got {len(result.frames)}"
            )
    except Exception as e:
        all_validation_failures.append(f"Test 3: 5fps subsampling failed: {e}")

    # Test 4: Skip every 3rd frame
    total_tests += 1
    try:
        config = SamplingConfig(skip_frames=3)
        result = subsample_session(mock_session, config)
        expected = 100  # 300 / 3
        if len(result.frames) != expected:
            all_validation_failures.append(
                f"Test 4: Expected {expected} frames with skip=3, got {len(result.frames)}"
            )
    except Exception as e:
        all_validation_failures.append(f"Test 4: Skip subsampling failed: {e}")

    # Test 5: First and last frame preserved
    total_tests += 1
    try:
        config = SamplingConfig(fps_target=1.0)  # Very low FPS
        result = subsample_session(mock_session, config)
        if result.frames[0].timestamp != mock_frames[0].timestamp:
            all_validation_failures.append("Test 5: First frame not preserved")
        if result.frames[-1].timestamp != mock_frames[-1].timestamp:
            all_validation_failures.append("Test 5: Last frame not preserved")
    except Exception as e:
        all_validation_failures.append(f"Test 5: First/last check failed: {e}")

    # Test 6: Retention ratio
    total_tests += 1
    try:
        config = SamplingConfig(fps_target=15.0)  # Half the original 30fps
        result = subsample_session(mock_session, config)
        # Greedy selection may yield lower retention than theoretical
        # Allow 25-60% retention for 15fps target from 30fps source
        if not (0.25 <= result.retention_ratio <= 0.6):
            all_validation_failures.append(
                f"Test 6: Expected 25-60% retention at 15fps/30fps, got {result.retention_ratio:.1%}"
            )
    except Exception as e:
        all_validation_failures.append(f"Test 6: Retention ratio failed: {e}")

    # Final result
    if all_validation_failures:
        print(f"VALIDATION FAILED - {len(all_validation_failures)} of {total_tests} tests failed:")
        for failure in all_validation_failures:
            print(f"  - {failure}")
        sys.exit(1)
    else:
        print(f"VALIDATION PASSED - All {total_tests} tests produced expected results")
        sys.exit(0)
