"""Session enumeration for LaMAR dataset.

This module provides functions to list and enumerate available
sessions within a LaMAR location directory.

Documentation:
    - LaMAR: https://lamar.ethz.ch/
    - LaMAR GitHub: https://github.com/microsoft/lamar-benchmark

Sample input:
    list_sessions(Path("data/CAB"))

Expected output:
    ["map", "query_hololens", "query_phone", "query_val_hololens", "query_val_phone"]
"""

from __future__ import annotations

from pathlib import Path

from loguru import logger


def list_sessions(location_dir: Path) -> list[str]:
    """List available sessions for a location in deterministic order.

    Sessions are sorted with mapping sessions first, then query sessions
    alphabetically. This ensures consistent behavior when auto-selecting
    sessions via --num-visits.

    Args:
        location_dir: Path to location (e.g., data/CAB)

    Returns:
        List of session IDs sorted: "map" first, then alphabetically

    Raises:
        FileNotFoundError: If sessions directory doesn't exist
    """
    sessions_dir = location_dir / "sessions"

    if not sessions_dir.exists():
        # Try direct location dir (some LaMAR structures vary)
        if location_dir.exists():
            subdirs = [d.name for d in location_dir.iterdir() if d.is_dir()]
            # Filter to likely session directories
            sessions = [
                s for s in subdirs
                if s not in {"raw", "colmap", "benchmark", "laser_scan"}
            ]
            if sessions:
                return _sort_sessions(sessions)

        raise FileNotFoundError(f"No sessions directory at {sessions_dir}")

    sessions = [d.name for d in sessions_dir.iterdir() if d.is_dir()]

    if not sessions:
        raise FileNotFoundError(f"No sessions found in {sessions_dir}")

    return _sort_sessions(sessions)


def _sort_sessions(sessions: list[str]) -> list[str]:
    """Sort sessions with mapping first, then alphabetically.

    Args:
        sessions: List of session names

    Returns:
        Sorted list with "map" first if present
    """
    def sort_key(s: str) -> tuple[int, str]:
        # "map" comes first
        if s == "map":
            return (0, s)
        # Then mapping-like sessions
        if "map" in s.lower():
            return (1, s)
        # Then everything else alphabetically
        return (2, s)

    return sorted(sessions, key=sort_key)


def get_session_path(location_dir: Path, session_id: str) -> Path:
    """Get the full path to a session directory.

    Args:
        location_dir: Path to location (e.g., data/CAB)
        session_id: Session identifier (e.g., "map")

    Returns:
        Path to session directory

    Raises:
        FileNotFoundError: If session doesn't exist
    """
    # Try sessions subdirectory first
    session_path = location_dir / "sessions" / session_id
    if session_path.exists():
        return session_path

    # Try direct subdirectory
    session_path = location_dir / session_id
    if session_path.exists():
        return session_path

    raise FileNotFoundError(
        f"Session '{session_id}' not found in {location_dir}. "
        f"Available: {list_sessions(location_dir)}"
    )


def session_exists(location_dir: Path, session_id: str) -> bool:
    """Check if a session exists.

    Args:
        location_dir: Path to location
        session_id: Session identifier

    Returns:
        True if session exists, False otherwise
    """
    try:
        get_session_path(location_dir, session_id)
        return True
    except FileNotFoundError:
        return False


if __name__ == "__main__":
    """Validation: Test session enumeration with mock directory."""
    import sys
    import tempfile

    all_validation_failures = []
    total_tests = 0

    # Create temporary test directory structure
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # Create mock LaMAR structure
        sessions_dir = tmpdir / "CAB" / "sessions"
        sessions_dir.mkdir(parents=True)
        (sessions_dir / "map").mkdir()
        (sessions_dir / "query_phone").mkdir()
        (sessions_dir / "query_hololens").mkdir()
        (sessions_dir / "query_val_phone").mkdir()

        # Test 1: List sessions
        total_tests += 1
        try:
            sessions = list_sessions(tmpdir / "CAB")
            if sessions[0] != "map":
                all_validation_failures.append(
                    f"Test 1: 'map' should be first, got {sessions}"
                )
            if len(sessions) != 4:
                all_validation_failures.append(
                    f"Test 1: Expected 4 sessions, got {len(sessions)}"
                )
        except Exception as e:
            all_validation_failures.append(f"Test 1: list_sessions failed: {e}")

        # Test 2: Sorting order
        total_tests += 1
        try:
            # map should be first, then alphabetical
            expected_order = ["map", "query_hololens", "query_phone", "query_val_phone"]
            if sessions != expected_order:
                all_validation_failures.append(
                    f"Test 2: Expected {expected_order}, got {sessions}"
                )
        except Exception as e:
            all_validation_failures.append(f"Test 2: Sorting test failed: {e}")

        # Test 3: Get session path
        total_tests += 1
        try:
            path = get_session_path(tmpdir / "CAB", "map")
            if not path.exists():
                all_validation_failures.append(f"Test 3: Path doesn't exist: {path}")
            if path.name != "map":
                all_validation_failures.append(f"Test 3: Wrong path: {path}")
        except Exception as e:
            all_validation_failures.append(f"Test 3: get_session_path failed: {e}")

        # Test 4: Session exists
        total_tests += 1
        try:
            if not session_exists(tmpdir / "CAB", "map"):
                all_validation_failures.append("Test 4: 'map' should exist")
            if session_exists(tmpdir / "CAB", "nonexistent"):
                all_validation_failures.append("Test 4: 'nonexistent' should not exist")
        except Exception as e:
            all_validation_failures.append(f"Test 4: session_exists failed: {e}")

        # Test 5: Missing location
        total_tests += 1
        try:
            list_sessions(tmpdir / "NONEXISTENT")
            all_validation_failures.append(
                "Test 5: Should raise FileNotFoundError for missing location"
            )
        except FileNotFoundError:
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
