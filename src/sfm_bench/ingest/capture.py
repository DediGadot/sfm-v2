"""LaMAR data loading and session handling.

This module provides functions to load session data from the LaMAR
dataset, including frame information and ground truth poses.

Documentation:
    - LaMAR: https://lamar.ethz.ch/
    - LaMAR Capture format: https://github.com/microsoft/lamar-benchmark/blob/main/CAPTURE.md

Sample input:
    session = load_session(Path("data"), "CAB", "map")

Expected output:
    SessionData with frames list, each containing timestamp, image_path, and pose_gt
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger


@dataclass
class FrameInfo:
    """Metadata for a single frame.

    Attributes:
        timestamp: Seconds from session start
        image_path: Absolute path to image file
        sensor_id: Which sensor captured this frame
        pose_gt: Ground truth pose (rotation, translation) if available
    """

    timestamp: float
    image_path: Path
    sensor_id: str
    pose_gt: dict | None = None


@dataclass
class SessionData:
    """Loaded session with frames and ground truth.

    Attributes:
        session_id: Session identifier (e.g., "map")
        location: Location name (e.g., "CAB")
        frames: List of frames sorted by timestamp
        sensors: Sensor calibration/intrinsics
        ground_truth_available: Whether GT poses are available
    """

    session_id: str
    location: str
    frames: list[FrameInfo] = field(default_factory=list)
    sensors: dict = field(default_factory=dict)
    ground_truth_available: bool = False

    @property
    def duration_seconds(self) -> float:
        """Total duration of the session in seconds."""
        if not self.frames or len(self.frames) < 2:
            return 0.0
        return self.frames[-1].timestamp - self.frames[0].timestamp

    @property
    def native_fps(self) -> float:
        """Approximate native frame rate of the session."""
        if len(self.frames) < 2:
            return 0.0
        duration = self.duration_seconds
        return len(self.frames) / duration if duration > 0 else 0.0


def load_session(
    data_dir: Path,
    location: str,
    session_id: str,
) -> SessionData:
    """Load a LaMAR session with all frames and metadata.

    This function wraps LaMAR's Capture API to extract frame information
    and ground truth poses. If scantools is not available, it falls back
    to direct file system traversal.

    Args:
        data_dir: Root data directory (contains CAB/, HGE/, LIN/)
        location: Location name (CAB, HGE, or LIN)
        session_id: Session identifier (e.g., "map", "query_phone")

    Returns:
        SessionData with frames sorted by timestamp

    Raises:
        FileNotFoundError: If session doesn't exist
        ValueError: If session has no valid frames
    """
    location_dir = data_dir / location

    # Try to use LaMAR's scantools if available
    try:
        return _load_session_scantools(location_dir, session_id, location)
    except ImportError:
        logger.debug("scantools not available, using fallback loader")
    except Exception as e:
        logger.warning(f"scantools loader failed: {e}, using fallback")

    # Fallback to direct file system traversal
    return _load_session_fallback(location_dir, session_id, location)


def _load_session_scantools(
    location_dir: Path,
    session_id: str,
    location: str,
) -> SessionData:
    """Load session using LaMAR's scantools library."""
    from scantools.capture import Capture

    capture = Capture.load(location_dir)

    if session_id not in capture.sessions:
        available = list(capture.sessions.keys())
        raise ValueError(f"Session '{session_id}' not found. Available: {available}")

    session = capture.sessions[session_id]
    frames = []

    # Extract frames from trajectories
    for timestamp, sensor_id in sorted(session.trajectories.key_pairs()):
        # Get image path for this sensor/timestamp
        image_path = _resolve_image_path_scantools(session, sensor_id, timestamp)
        if image_path is None:
            continue

        # Get ground truth pose if available
        pose_gt = None
        try:
            T_w_i = session.trajectories[timestamp, sensor_id]
            pose_gt = {
                "rotation": T_w_i.R.tolist(),
                "translation": T_w_i.t.tolist(),
            }
        except (KeyError, AttributeError):
            pass

        frames.append(FrameInfo(
            timestamp=float(timestamp),
            image_path=image_path,
            sensor_id=sensor_id,
            pose_gt=pose_gt,
        ))

    frames.sort(key=lambda f: f.timestamp)

    session_data = SessionData(
        session_id=session_id,
        location=location,
        frames=frames,
        sensors=dict(session.sensors) if hasattr(session, 'sensors') else {},
        ground_truth_available=any(f.pose_gt is not None for f in frames),
    )

    logger.info(
        f"Loaded {location}/{session_id}: {len(frames)} frames, "
        f"{session_data.native_fps:.1f} fps, GT={'yes' if session_data.ground_truth_available else 'no'}"
    )

    return session_data


def _resolve_image_path_scantools(session, sensor_id: str, timestamp: float) -> Path | None:
    """Resolve image file path using scantools session object."""
    try:
        # Try to get image data for this sensor/timestamp
        if hasattr(session, 'images') and (timestamp, sensor_id) in session.images:
            image_data = session.images[timestamp, sensor_id]
            if hasattr(image_data, 'path'):
                return Path(image_data.path)

        # Try records if available
        if hasattr(session, 'records'):
            for record_type in ['images', 'camera']:
                if hasattr(session.records, record_type):
                    records = getattr(session.records, record_type)
                    if sensor_id in records:
                        sensor_records = records[sensor_id]
                        for ts, path in sensor_records.items():
                            if abs(ts - timestamp) < 0.001:  # 1ms tolerance
                                return Path(path)
    except Exception:
        pass

    return None


def _load_session_fallback(
    location_dir: Path,
    session_id: str,
    location: str,
) -> SessionData:
    """Load session from LaMAR file format.

    LaMAR format:
        {location}/sessions/{session_id}/images.txt - image list
        {location}/sessions/{session_id}/trajectories.txt - GT poses
        {location}/sessions/{session_id}/raw_data/{subsession}/images/ - actual images
    """
    session_path = location_dir / "sessions" / session_id

    if not session_path.exists():
        raise FileNotFoundError(f"Session not found: {session_path}")

    # Parse images.txt: timestamp, sensor_id, image_path
    images_file = session_path / "images.txt"
    if not images_file.exists():
        raise FileNotFoundError(f"images.txt not found: {images_file}")

    # Parse trajectories.txt for ground truth poses
    poses = _load_lamar_trajectories(session_path / "trajectories.txt")

    frames = []
    raw_data_dir = session_path / "raw_data"

    # Group frames by subsession for proper timestamp handling
    # LaMAR timestamps are relative to each subsession, not global
    subsession_frames: dict[str, list[tuple[int, str, str, dict | None]]] = {}

    with open(images_file) as f:
        for line in f:
            line = line.strip()
            if line.startswith("#") or not line:
                continue

            parts = line.split(", ")
            if len(parts) < 3:
                continue

            timestamp_str = parts[0]
            sensor_id = parts[1]
            rel_image_path = parts[2]

            # Build absolute image path
            image_path = raw_data_dir / rel_image_path
            if not image_path.exists():
                continue

            # Extract subsession from sensor_id (format: "subsession/camera_name")
            subsession = sensor_id.rsplit("/", 1)[0]

            # Match pose by looking up device_id from sensor_id
            pose_gt = None
            device_key = f"{timestamp_str}, {subsession}"
            if device_key in poses:
                pose_gt = poses[device_key]
            else:
                # Try matching by timestamp alone
                for pose_key in poses:
                    if pose_key.startswith(f"{timestamp_str},"):
                        pose_gt = poses[pose_key]
                        break

            if subsession not in subsession_frames:
                subsession_frames[subsession] = []

            subsession_frames[subsession].append((
                int(timestamp_str),
                sensor_id,
                str(image_path.resolve()),
                pose_gt,
            ))

    if not subsession_frames:
        raise ValueError(f"No valid frames found in session {session_id}")

    # Process each subsession: sort by timestamp and assign sequential times
    # This ensures proper temporal ordering for COLMAP
    cumulative_time = 0.0
    frame_interval = 1.0 / 30.0  # Assume ~30 FPS within subsessions

    for subsession in sorted(subsession_frames.keys()):
        sub_frames = subsession_frames[subsession]
        # Sort by raw timestamp within subsession
        sub_frames.sort(key=lambda x: x[0])

        for raw_ts, sensor_id, image_path_str, pose_gt in sub_frames:
            frames.append(FrameInfo(
                timestamp=cumulative_time,
                image_path=Path(image_path_str),
                sensor_id=sensor_id,
                pose_gt=pose_gt,
            ))
            cumulative_time += frame_interval

    session_data = SessionData(
        session_id=session_id,
        location=location,
        frames=frames,
        sensors={},
        ground_truth_available=any(f.pose_gt is not None for f in frames),
    )

    logger.info(
        f"Loaded {location}/{session_id}: {len(frames)} frames, "
        f"{session_data.duration_seconds:.1f}s, {session_data.native_fps:.1f} fps, "
        f"GT={'yes' if session_data.ground_truth_available else 'no'}"
    )

    return session_data


def _load_lamar_trajectories(traj_path: Path) -> dict:
    """Parse LaMAR trajectories.txt format.

    Format: timestamp, device_id, qw, qx, qy, qz, tx, ty, tz
    """
    poses = {}

    if not traj_path.exists():
        return poses

    try:
        with open(traj_path) as f:
            for line in f:
                line = line.strip()
                if line.startswith("#") or not line:
                    continue

                parts = line.split(", ")
                if len(parts) < 9:
                    continue

                timestamp = parts[0]
                device_id = parts[1]
                qw, qx, qy, qz = map(float, parts[2:6])
                tx, ty, tz = map(float, parts[6:9])

                # Create rotation matrix from quaternion
                from scipy.spatial.transform import Rotation

                R = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()

                key = f"{timestamp}, {device_id.rsplit('/', 1)[0]}"
                poses[key] = {
                    "rotation": R.tolist(),
                    "translation": [tx, ty, tz],
                    "quaternion": [qw, qx, qy, qz],
                }
    except Exception as e:
        logger.warning(f"Failed to parse trajectories: {e}")

    return poses


def _infer_timestamp(image_path: Path, index: int) -> float:
    """Infer timestamp from image filename or use index.

    Tries common naming patterns:
    - frame_000001.jpg -> use index
    - 1234567890.123.jpg -> use as timestamp
    - image_001_1234567890.jpg -> extract timestamp
    """
    stem = image_path.stem

    # Try to extract numeric timestamp
    import re

    # Pattern: pure numeric (possibly with decimal)
    match = re.match(r'^(\d+(?:\.\d+)?)$', stem)
    if match:
        return float(match.group(1))

    # Pattern: prefix_timestamp
    match = re.search(r'(\d{10,})(?:\.(\d+))?', stem)
    if match:
        ts = float(match.group(1))
        if match.group(2):
            ts += float(f"0.{match.group(2)}")
        # If timestamp looks like Unix epoch (seconds), convert
        if ts > 1e9:
            # Normalize to seconds from start (assume first image is t=0)
            return ts / 1e9 if ts > 1e12 else ts

    # Pattern: frame index (frame_000001)
    match = re.search(r'(\d+)', stem)
    if match:
        # Assume 30fps for frame-numbered sequences
        return int(match.group(1)) / 30.0

    # Fallback: use index assuming 30fps
    return index / 30.0


def _load_poses_fallback(session_path: Path) -> dict:
    """Load poses from common file formats."""
    poses = {}

    # Try COLMAP format
    images_txt = session_path / "sparse" / "images.txt"
    if images_txt.exists():
        poses.update(_parse_colmap_images(images_txt))

    # Try trajectory.txt
    traj_txt = session_path / "trajectory.txt"
    if traj_txt.exists():
        poses.update(_parse_trajectory_txt(traj_txt))

    return poses


def _parse_colmap_images(path: Path) -> dict:
    """Parse COLMAP images.txt format."""
    poses = {}
    try:
        with open(path) as f:
            lines = f.readlines()

        i = 0
        while i < len(lines):
            line = lines[i].strip()
            if line.startswith("#") or not line:
                i += 1
                continue

            parts = line.split()
            if len(parts) >= 10:
                # IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME
                qw, qx, qy, qz = map(float, parts[1:5])
                tx, ty, tz = map(float, parts[5:8])
                name = parts[9]

                poses[name] = {
                    "rotation": [[qw, qx, qy, qz]],  # Quaternion
                    "translation": [tx, ty, tz],
                }

            i += 2  # Skip the 2D points line
    except Exception as e:
        logger.debug(f"Failed to parse COLMAP images.txt: {e}")

    return poses


def _parse_trajectory_txt(path: Path) -> dict:
    """Parse simple trajectory format (timestamp tx ty tz qx qy qz qw)."""
    poses = {}
    try:
        with open(path) as f:
            for i, line in enumerate(f):
                line = line.strip()
                if line.startswith("#") or not line:
                    continue

                parts = line.split()
                if len(parts) >= 8:
                    tx, ty, tz = map(float, parts[1:4])
                    qx, qy, qz, qw = map(float, parts[4:8])

                    poses[i] = {
                        "rotation": [[qw, qx, qy, qz]],
                        "translation": [tx, ty, tz],
                    }
    except Exception as e:
        logger.debug(f"Failed to parse trajectory.txt: {e}")

    return poses


if __name__ == "__main__":
    """Validation: Test session loading with mock LaMAR data."""
    import sys
    import tempfile

    all_validation_failures = []
    total_tests = 0

    # Create temporary test directory with mock LaMAR structure
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # Create mock LaMAR session structure
        session_dir = tmpdir / "CAB" / "sessions" / "map"
        session_dir.mkdir(parents=True)
        raw_data_dir = session_dir / "raw_data" / "test_subsession" / "images"
        raw_data_dir.mkdir(parents=True)

        # Create mock images
        for i in range(10):
            img_path = raw_data_dir / f"{1000 + i}.jpg"
            img_path.write_bytes(b"fake image data")

        # Create images.txt (LaMAR format: timestamp, sensor_id, image_path)
        images_txt = session_dir / "images.txt"
        with open(images_txt, "w") as f:
            f.write("# timestamp, sensor_id, image_path\n")
            for i in range(10):
                f.write(f"{1000 + i}, test_subsession/cam, test_subsession/images/{1000 + i}.jpg\n")

        # Create trajectories.txt (LaMAR format)
        traj_txt = session_dir / "trajectories.txt"
        with open(traj_txt, "w") as f:
            f.write("# timestamp, device_id, qw, qx, qy, qz, tx, ty, tz\n")
            for i in range(10):
                f.write(f"{1000 + i}, test_subsession/traj, 1.0, 0.0, 0.0, 0.0, {i}, 0.0, 0.0\n")

        # Test 1: Load session
        total_tests += 1
        try:
            session = load_session(tmpdir, "CAB", "map")
            if session.session_id != "map":
                all_validation_failures.append(
                    f"Test 1: Expected session_id 'map', got '{session.session_id}'"
                )
            if len(session.frames) != 10:
                all_validation_failures.append(
                    f"Test 1: Expected 10 frames, got {len(session.frames)}"
                )
        except Exception as e:
            all_validation_failures.append(f"Test 1: load_session failed: {e}")

        # Test 2: Frames sorted by timestamp
        total_tests += 1
        try:
            timestamps = [f.timestamp for f in session.frames]
            if timestamps != sorted(timestamps):
                all_validation_failures.append(
                    f"Test 2: Frames not sorted by timestamp"
                )
        except Exception as e:
            all_validation_failures.append(f"Test 2: Timestamp check failed: {e}")

        # Test 3: Duration and FPS
        total_tests += 1
        try:
            duration = session.duration_seconds
            fps = session.native_fps
            if duration <= 0:
                all_validation_failures.append(
                    f"Test 3: Duration should be > 0, got {duration}"
                )
            if fps <= 0:
                all_validation_failures.append(
                    f"Test 3: FPS should be > 0, got {fps}"
                )
        except Exception as e:
            all_validation_failures.append(f"Test 3: Duration/FPS check failed: {e}")

        # Test 4: Frame paths are absolute
        total_tests += 1
        try:
            for frame in session.frames:
                if not frame.image_path.is_absolute():
                    all_validation_failures.append(
                        f"Test 4: Frame path not absolute: {frame.image_path}"
                    )
                    break
        except Exception as e:
            all_validation_failures.append(f"Test 4: Path check failed: {e}")

        # Test 5: Invalid session
        total_tests += 1
        try:
            load_session(tmpdir, "CAB", "nonexistent")
            all_validation_failures.append(
                "Test 5: Should raise error for nonexistent session"
            )
        except (FileNotFoundError, ValueError):
            pass  # Expected
        except Exception as e:
            all_validation_failures.append(f"Test 5: Wrong exception type: {e}")

    # Final result
    if all_validation_failures:
        print(f"VALIDATION FAILED - {len(all_validation_failures)} of {total_tests} tests failed:")
        for failure in all_validation_failures:
            print(f"  - {failure}")
        sys.exit(1)
    else:
        print(f"VALIDATION PASSED - All {total_tests} tests produced expected results")
        sys.exit(0)
