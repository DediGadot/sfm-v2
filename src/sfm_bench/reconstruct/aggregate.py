"""Multi-visit frame aggregation.

This module provides functions to aggregate frames from multiple
visits into a single image directory for COLMAP reconstruction.

Documentation:
    - COLMAP Sequential Matching: https://colmap.github.io/tutorial.html

Sample input:
    aggregated = aggregate_visits([sampled1, sampled2], output_dir)

Expected output:
    AggregatedVisits with combined images directory and frame mapping
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from sfm_bench.sampling.frame_sampler import SampledSession


@dataclass
class AggregatedVisits:
    """Combined frames from multiple visits.

    Attributes:
        sessions: List of sampled sessions
        images_dir: Path to combined image directory
        total_frames: Total number of frames across all visits
        frame_mapping: Mapping from filename to metadata
    """

    sessions: list[SampledSession]
    images_dir: Path
    total_frames: int
    frame_mapping: dict[str, dict]


def aggregate_visits(
    sampled_sessions: list[SampledSession],
    output_dir: Path,
    symlink: bool = True,
) -> AggregatedVisits:
    """Aggregate frames from multiple visits into single image directory.

    Frames are named to preserve visit ordering and enable sequential matching
    within visits while allowing cross-visit matching via loop detection.

    Naming scheme: v{visit}_frame_{idx:06d}.jpg
        - Groups frames by visit for sequential matcher
        - Loop detection finds cross-visit correspondences

    Args:
        sampled_sessions: List of sampled sessions (one per visit)
        output_dir: Where to create aggregated image directory
        symlink: If True, create symlinks; if False, copy files

    Returns:
        AggregatedVisits with combined image directory
    """
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    frame_mapping = {}
    total_frames = 0

    for visit_idx, session in enumerate(sampled_sessions):
        visit_id = session.original.session_id

        for frame_idx, frame in enumerate(session.frames):
            # Naming: v{visit}_frame_{idx}.jpg
            # Sequential matcher will match within each visit's sequence
            # Loop detection handles cross-visit matching
            ext = frame.image_path.suffix
            filename = f"v{visit_idx:02d}_frame_{frame_idx:06d}{ext}"
            dest_path = images_dir / filename

            if symlink:
                if dest_path.exists() or dest_path.is_symlink():
                    dest_path.unlink()
                dest_path.symlink_to(frame.image_path.resolve())
            else:
                shutil.copy2(frame.image_path, dest_path)

            frame_mapping[filename] = {
                "visit_idx": visit_idx,
                "visit_id": visit_id,
                "frame_idx": frame_idx,
                "original_path": str(frame.image_path),
                "timestamp": frame.timestamp,
                "sensor_id": frame.sensor_id,
                "pose_gt": frame.pose_gt,
            }
            total_frames += 1

    # Write mapping for evaluation stage
    mapping_file = output_dir / "frame_mapping.json"
    mapping_file.write_text(json.dumps(frame_mapping, indent=2))

    # Write visit summary
    visit_summary = []
    for i, session in enumerate(sampled_sessions):
        visit_summary.append({
            "visit_idx": i,
            "session_id": session.original.session_id,
            "location": session.original.location,
            "num_frames": len(session.frames),
            "effective_fps": session.effective_fps,
            "native_fps": session.original.native_fps,
            "retention_ratio": session.retention_ratio,
        })

    summary_file = output_dir / "visits_summary.json"
    summary_file.write_text(json.dumps(visit_summary, indent=2))

    logger.info(
        f"Aggregated {len(sampled_sessions)} visits: {total_frames} total frames "
        f"({', '.join(f'{s.original.session_id}:{len(s.frames)}' for s in sampled_sessions)})"
    )

    return AggregatedVisits(
        sessions=sampled_sessions,
        images_dir=images_dir,
        total_frames=total_frames,
        frame_mapping=frame_mapping,
    )


def load_frame_mapping(output_dir: Path) -> dict[str, dict]:
    """Load frame mapping from output directory.

    Args:
        output_dir: Experiment output directory

    Returns:
        Frame mapping dictionary
    """
    mapping_file = output_dir / "frame_mapping.json"
    if not mapping_file.exists():
        # Try aggregated subdirectory
        mapping_file = output_dir / "aggregated" / "frame_mapping.json"

    if not mapping_file.exists():
        raise FileNotFoundError(f"Frame mapping not found at {mapping_file}")

    with open(mapping_file) as f:
        return json.load(f)


if __name__ == "__main__":
    """Validation: Test multi-visit aggregation."""
    import sys
    import tempfile

    from sfm_bench.ingest.capture import FrameInfo, SessionData

    all_validation_failures = []
    total_tests = 0

    # Create mock sessions
    def create_mock_session(session_id: str, num_frames: int) -> SampledSession:
        frames = [
            FrameInfo(
                timestamp=i / 30.0,
                image_path=Path(f"/fake/{session_id}/frame_{i:06d}.jpg"),
                sensor_id="camera_0",
                pose_gt={"rotation": [[1, 0, 0, 0]], "translation": [i, 0, 0]} if i % 2 == 0 else None,
            )
            for i in range(num_frames)
        ]
        session = SessionData(
            session_id=session_id,
            location="TEST",
            frames=frames,
            sensors={},
            ground_truth_available=True,
        )
        return SampledSession(
            original=session,
            frames=frames,
            sampling_config=None,
        )

    session1 = create_mock_session("map", 50)
    session2 = create_mock_session("query_phone", 30)

    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir)

        # Test 1: Aggregate two sessions
        total_tests += 1
        try:
            result = aggregate_visits([session1, session2], output_dir, symlink=False)
            if result.total_frames != 80:
                all_validation_failures.append(
                    f"Test 1: Expected 80 total frames, got {result.total_frames}"
                )
        except Exception as e:
            all_validation_failures.append(f"Test 1: Aggregation failed: {e}")

        # Test 2: Frame naming convention
        total_tests += 1
        try:
            # First visit should have v00_ prefix
            v00_frames = [f for f in result.frame_mapping.keys() if f.startswith("v00_")]
            v01_frames = [f for f in result.frame_mapping.keys() if f.startswith("v01_")]
            if len(v00_frames) != 50:
                all_validation_failures.append(
                    f"Test 2: Expected 50 v00_ frames, got {len(v00_frames)}"
                )
            if len(v01_frames) != 30:
                all_validation_failures.append(
                    f"Test 2: Expected 30 v01_ frames, got {len(v01_frames)}"
                )
        except Exception as e:
            all_validation_failures.append(f"Test 2: Frame naming check failed: {e}")

        # Test 3: Frame mapping contains correct metadata
        total_tests += 1
        try:
            sample_frame = "v00_frame_000000.jpg"
            if sample_frame not in result.frame_mapping:
                all_validation_failures.append(f"Test 3: {sample_frame} not in mapping")
            else:
                meta = result.frame_mapping[sample_frame]
                if meta["visit_idx"] != 0:
                    all_validation_failures.append(
                        f"Test 3: Wrong visit_idx: {meta['visit_idx']}"
                    )
                if meta["visit_id"] != "map":
                    all_validation_failures.append(
                        f"Test 3: Wrong visit_id: {meta['visit_id']}"
                    )
        except Exception as e:
            all_validation_failures.append(f"Test 3: Metadata check failed: {e}")

        # Test 4: Ground truth preserved in mapping
        total_tests += 1
        try:
            # Frame 0 should have pose_gt (we set every even frame)
            meta = result.frame_mapping["v00_frame_000000.jpg"]
            if meta["pose_gt"] is None:
                all_validation_failures.append("Test 4: pose_gt not preserved for frame 0")
            # Frame 1 should not have pose_gt
            meta = result.frame_mapping["v00_frame_000001.jpg"]
            if meta["pose_gt"] is not None:
                all_validation_failures.append("Test 4: Frame 1 should have no pose_gt")
        except Exception as e:
            all_validation_failures.append(f"Test 4: GT preservation check failed: {e}")

        # Test 5: Visits summary file created
        total_tests += 1
        try:
            summary_file = output_dir / "visits_summary.json"
            if not summary_file.exists():
                all_validation_failures.append("Test 5: visits_summary.json not created")
            else:
                with open(summary_file) as f:
                    summary = json.load(f)
                if len(summary) != 2:
                    all_validation_failures.append(
                        f"Test 5: Expected 2 visits in summary, got {len(summary)}"
                    )
        except Exception as e:
            all_validation_failures.append(f"Test 5: Summary file check failed: {e}")

        # Test 6: Load frame mapping
        total_tests += 1
        try:
            loaded = load_frame_mapping(output_dir)
            if len(loaded) != 80:
                all_validation_failures.append(
                    f"Test 6: Loaded mapping has {len(loaded)} frames, expected 80"
                )
        except Exception as e:
            all_validation_failures.append(f"Test 6: load_frame_mapping failed: {e}")

    # Final result
    if all_validation_failures:
        print(f"VALIDATION FAILED - {len(all_validation_failures)} of {total_tests} tests failed:")
        for failure in all_validation_failures:
            print(f"  - {failure}")
        sys.exit(1)
    else:
        print(f"VALIDATION PASSED - All {total_tests} tests produced expected results")
        sys.exit(0)
