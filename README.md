# SfM Benchmark

**Assess how frame rate (FPS) and number of visits impact 3D map coverage and accuracy using COLMAP and the LaMAR dataset.**

SfM Benchmark is a modular, pipeline-based framework for systematically studying the relationship between video capture parameters and 3D reconstruction quality. It enables researchers and practitioners to answer questions like:

- How much does reducing frame rate affect reconstruction coverage?
- Does capturing a space multiple times (multiple visits) improve accuracy?
- What's the optimal balance between capture effort and reconstruction quality?

---

## Table of Contents

- [Key Features](#key-features)
- [Architecture Overview](#architecture-overview)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [CLI Reference](#cli-reference)
- [Configuration](#configuration)
- [Pipeline Stages](#pipeline-stages)
- [Metrics](#metrics)
- [Output Structure](#output-structure)
- [Project Structure](#project-structure)
- [Dependencies](#dependencies)
- [Dataset Setup](#dataset-setup)
- [Module Validation](#module-validation)
- [API Reference](#api-reference)
- [Contributing](#contributing)
- [License](#license)

---

## Key Features

- **FPS Impact Analysis**: Subsample video frames to simulate different capture rates (1 FPS to 30+ FPS)
- **Multi-Visit Studies**: Combine frames from multiple capture sessions to study coverage improvement
- **Three Quality Metrics**:
  - Spatial coverage (% of ground truth space reconstructed)
  - Pose accuracy (camera pose error vs ground truth)
  - Reprojection error (internal consistency)
- **COLMAP Integration**: Full support for COLMAP sparse reconstruction via PyCOLMAP or CLI fallback
- **LaMAR Dataset Support**: Built-in support for the LaMAR benchmark dataset (CAB, HGE, LIN locations)
- **Reproducible Experiments**: Configuration-based experiments with unique IDs and frozen configs
- **Batch Processing**: Run multiple experiments from a single YAML configuration
- **Comprehensive Reporting**: JSON results for programmatic analysis, Markdown reports for humans

---

## Architecture Overview

The framework follows a linear pipeline architecture where each stage is independent and caches results to disk:

```
                                    +-------------------+
                                    |    CLI / API      |
                                    +--------+----------+
                                             |
                                             v
+----------------+    +----------------+    +----------------+
|    Config      |<---|    Executor    |--->|    Report      |
| (Pydantic)     |    | (Orchestrator) |    | (JSON/MD)      |
+----------------+    +--------+-------+    +----------------+
                               |
         +---------------------+---------------------+
         |           |              |                |
         v           v              v                v
+--------+--+  +-----+------+  +----+-------+  +-----+-------+
|   Ingest  |->|  Sampling  |->| Aggregate  |->| Reconstruct |
| (LaMAR)   |  | (FPS ctrl) |  | (Combine)  |  |  (COLMAP)   |
+-----------+  +------------+  +------------+  +------+------+
                                                      |
                                                      v
                                               +------+------+
                                               |  Evaluate   |
                                               | - Coverage  |
                                               | - Pose Acc. |
                                               | - Reproj.   |
                                               +-------------+
```

**Data Flow:**
1. **Ingest**: Load session data from LaMAR dataset (frames, timestamps, ground truth poses)
2. **Sampling**: Subsample frames based on target FPS or skip interval
3. **Aggregate**: Combine frames from multiple visits into a single image directory
4. **Reconstruct**: Run COLMAP sparse reconstruction (feature extraction, matching, mapping)
5. **Evaluate**: Compute coverage, pose accuracy, and reprojection error metrics
6. **Report**: Generate JSON and Markdown outputs

---

## Installation

### Prerequisites

- Python 3.11 or higher
- [uv](https://docs.astral.sh/uv/) package manager (recommended)
- COLMAP (for reconstruction)
- PyCOLMAP (Python bindings, installed automatically)

### Setup

```bash
# Clone the repository
git clone <repository-url>
cd sfm-v2

# Create virtual environment and install dependencies
uv venv
source .venv/bin/activate

# Install package with dependencies
uv sync
```

### Verify Installation

```bash
# Check CLI is available
uv run sfm-bench --help

# Verify PyCOLMAP installation
uv run python -c "import pycolmap; print('PyCOLMAP OK')"
```

---

## Quick Start

### 1. Download LaMAR Dataset

```bash
# Interactive dataset downloader
uv run python download_lamar_dataset.py

# Select option 4 for CAB scene (Benchmark + COLMAP, ~18 GB)
```

### 2. List Available Sessions

```bash
uv run sfm-bench list-available CAB --data datasets/lamar/benchmark
```

### 3. Run Your First Experiment

```bash
# Single visit at 5 FPS
uv run sfm-bench run \
    --name "cab_5fps_single" \
    --location CAB \
    --num-visits 1 \
    --fps 5 \
    --data datasets/lamar/benchmark
```

### 4. View Results

```bash
# Results are saved to outputs/cab_5fps_single_<hash>/
cat outputs/cab_5fps_single_*/report.md
```

### 5. Run a Comparison Study

```bash
# Compare different FPS settings
for fps in 1 5 10 30; do
    uv run sfm-bench run \
        --name "cab_${fps}fps" \
        --location CAB \
        --num-visits 1 \
        --fps $fps \
        --data datasets/lamar/benchmark
done
```

---

## CLI Reference

### `sfm-bench run`

Run a single reconstruction experiment.

```
Usage: sfm-bench run [OPTIONS]

Options:
  -n, --name TEXT              Experiment name (required)
  -l, --location [CAB|HGE|LIN] LaMAR location (required)
  -v, --num-visits INT         Number of visits (auto-selects sessions)
  -s, --session TEXT           Explicit session IDs (repeatable)
  --fps FLOAT                  Target FPS (subsamples frames)
  --skip INT                   Skip every N frames (alternative to --fps)
  -m, --matcher TEXT           Matching: sequential, exhaustive, vocab_tree
  --overlap INT                Sequential matcher frame overlap (default: 10)
  --loop/--no-loop             Enable/disable loop detection (default: enabled)
  --voxel FLOAT                Coverage voxel size in meters (default: 0.1)
  -o, --output PATH            Output directory (default: outputs)
  -d, --data PATH              LaMAR data directory (default: data)
  --dry-run                    Print config without running
  -V, --verbose                Enable verbose logging
```

**Examples:**

```bash
# Single session at 10 FPS
uv run sfm-bench run -n "test_10fps" -l CAB -v 1 --fps 10

# Two visits with explicit sessions
uv run sfm-bench run -n "multi_visit" -l CAB \
    -s map -s query_phone --fps 5

# Dry run to preview configuration
uv run sfm-bench run -n "preview" -l CAB -v 1 --fps 5 --dry-run
```

### `sfm-bench list-available`

List available sessions for a location.

```
Usage: sfm-bench list-available [OPTIONS] LOCATION

Arguments:
  LOCATION  LaMAR location (CAB, HGE, or LIN)

Options:
  -d, --data PATH  LaMAR data directory
```

### `sfm-bench batch`

Run multiple experiments from a YAML configuration file.

```
Usage: sfm-bench batch [OPTIONS] CONFIG_FILE

Arguments:
  CONFIG_FILE  YAML file with experiment configurations

Options:
  -o, --output PATH   Output directory
  -d, --data PATH     LaMAR data directory
  -c, --continue      Continue on experiment failure
```

### `sfm-bench report`

Regenerate report from completed experiment results.

```
Usage: sfm-bench report [OPTIONS] EXPERIMENT_DIR

Arguments:
  EXPERIMENT_DIR  Experiment output directory

Options:
  -f, --format TEXT  Output format: markdown, json
```

---

## Configuration

### Single Experiment Configuration

Configuration is handled via Pydantic models for validation and serialization:

```python
from sfm_bench.config import (
    ExperimentConfig, VisitConfig, SessionRef,
    Location, SamplingConfig, ReconstructConfig
)

config = ExperimentConfig(
    name="cab_2visits_5fps",
    description="Two visits at 5 FPS for coverage study",
    visits=[
        VisitConfig(
            session=SessionRef(location=Location.CAB, session_id="map"),
            sampling=SamplingConfig(fps_target=5.0)
        ),
        VisitConfig(
            session=SessionRef(location=Location.CAB, session_id="query_phone"),
            sampling=SamplingConfig(fps_target=5.0)
        ),
    ],
    reconstruct=ReconstructConfig(
        matcher="sequential",
        sequential_overlap=10,
        loop_detection=True
    )
)
```

### Batch Configuration (YAML)

```yaml
experiments:
  # FPS sweep study
  - name: cab_fps_1
    visits:
      - session:
          location: CAB
          session_id: map
        sampling:
          fps_target: 1.0

  - name: cab_fps_5
    visits:
      - session:
          location: CAB
          session_id: map
        sampling:
          fps_target: 5.0

  - name: cab_fps_10
    visits:
      - session:
          location: CAB
          session_id: map
        sampling:
          fps_target: 10.0

  # Multi-visit study
  - name: cab_2visits
    visits:
      - session:
          location: CAB
          session_id: map
        sampling:
          fps_target: 5.0
      - session:
          location: CAB
          session_id: query_phone
        sampling:
          fps_target: 5.0
```

---

## Pipeline Stages

### Stage 1: Ingest

**Module:** `sfm_bench.ingest`

Loads session data from the LaMAR dataset structure. Supports both the official scantools library and a fallback file-system traversal method.

- **Input:** LaMAR data directory, location, session ID
- **Output:** `SessionData` with frames list, timestamps, and ground truth poses

```python
from sfm_bench.ingest.capture import load_session

session = load_session(
    data_dir=Path("data"),
    location="CAB",
    session_id="map"
)
print(f"Loaded {len(session.frames)} frames at {session.native_fps:.1f} FPS")
```

### Stage 2: Sampling

**Module:** `sfm_bench.sampling`

Subsamples frames to simulate different capture frame rates.

- **FPS-based:** Selects frames at regular time intervals to achieve target FPS
- **Skip-based:** Keeps every Nth frame
- Always preserves first and last frames for maximum coverage

```python
from sfm_bench.sampling.frame_sampler import subsample_session
from sfm_bench.config import SamplingConfig

config = SamplingConfig(fps_target=5.0)
sampled = subsample_session(session, config)
print(f"Retained {sampled.retention_ratio:.1%} of frames")
```

### Stage 3: Aggregate

**Module:** `sfm_bench.reconstruct.aggregate`

Combines frames from multiple visits into a single image directory with sequential naming for COLMAP's sequential matcher.

- **Naming scheme:** `v{visit}_frame_{idx:06d}.jpg`
- Creates frame mapping JSON for later evaluation
- Generates visit summary with statistics

```python
from sfm_bench.reconstruct.aggregate import aggregate_visits

aggregated = aggregate_visits(
    sampled_sessions=[sampled1, sampled2],
    output_dir=Path("outputs/experiment/aggregated")
)
print(f"Combined {aggregated.total_frames} frames from {len(aggregated.sessions)} visits")
```

### Stage 4: Reconstruct

**Module:** `sfm_bench.reconstruct.pipeline`

Runs the full COLMAP sparse reconstruction pipeline:

1. **Feature Extraction:** SIFT features (CPU or GPU)
2. **Feature Matching:** Sequential, exhaustive, or vocabulary tree
3. **Incremental Mapping:** Bundle adjustment and triangulation

```python
from sfm_bench.reconstruct.pipeline import run_reconstruction
from sfm_bench.config import ReconstructConfig

config = ReconstructConfig(
    matcher="sequential",
    sequential_overlap=10,
    loop_detection=True,
    use_gpu=False
)

result = run_reconstruction(
    images_dir=Path("aggregated/images"),
    output_dir=Path("reconstruction"),
    config=config
)
print(f"Registered {result.num_registered_images} images, {result.num_points3d} 3D points")
```

### Stage 5: Evaluate

**Module:** `sfm_bench.evaluate`

Computes three quality metrics:

#### Spatial Coverage
Voxel-based comparison of reconstructed point cloud to ground truth laser scan.

```python
from sfm_bench.evaluate.coverage import compute_spatial_coverage

result = compute_spatial_coverage(
    reconstructed_points=points,
    ground_truth_path=Path("laser_scan.ply"),
    voxel_size_m=0.1
)
print(f"Coverage: {result.coverage_ratio:.1%}")
```

#### Pose Accuracy
Umeyama alignment of estimated poses to ground truth, computing translation and rotation errors.

```python
from sfm_bench.evaluate.pose_accuracy import compute_pose_accuracy

result = compute_pose_accuracy(
    reconstruction=recon,
    frame_mapping=mapping
)
print(f"Translation error: {result.translation_error_median_m*100:.1f} cm")
```

#### Reprojection Error
Internal consistency metric from COLMAP reconstruction.

```python
from sfm_bench.evaluate.reprojection import compute_reprojection_error

result = compute_reprojection_error(reconstruction)
print(f"Mean reprojection error: {result.mean_error_px:.3f} px")
```

### Stage 6: Report

**Module:** `sfm_bench.report`

Generates machine-readable JSON and human-readable Markdown reports.

```python
from sfm_bench.report.generator import save_results_json, generate_markdown_report

save_results_json(results, Path("results.json"))
generate_markdown_report(results, Path("report.md"))
```

---

## Metrics

| Metric | Description | Good Values |
|--------|-------------|-------------|
| **Spatial Coverage** | % of ground truth space (laser scan) covered by reconstruction | > 80% |
| **Translation Error** | Camera position error vs ground truth (cm, median) | < 5 cm |
| **Rotation Error** | Camera orientation error vs ground truth (degrees, median) | < 1 degree |
| **Reprojection Error** | 2D feature re-projection error (pixels, mean) | < 1.0 px |
| **Registration Rate** | % of input images successfully registered | > 90% |

---

## Output Structure

Each experiment generates a self-contained output directory:

```
outputs/{experiment_id}/
|-- config.json              # Frozen experiment configuration
|-- aggregated/
|   |-- images/              # Symlinks to sampled frames
|   |-- frame_mapping.json   # Filename -> metadata mapping
|   |-- visits_summary.json  # Per-visit statistics
|-- reconstruction/
|   |-- database.db          # COLMAP SQLite database
|   |-- sparse/              # Sparse reconstruction(s)
|       |-- 0/               # Best model
|           |-- cameras.bin
|           |-- images.bin
|           |-- points3D.bin
|-- results.json             # Machine-readable results
|-- report.md                # Human-readable report
```

---

## Project Structure

```
sfm-v2/
|-- pyproject.toml              # Package configuration and dependencies
|-- README.md                   # This file
|-- download_lamar_dataset.py   # Interactive dataset downloader
|-- src/
|   |-- sfm_bench/
|       |-- __init__.py         # Package metadata
|       |-- cli.py              # Typer CLI application
|       |-- config.py           # Pydantic configuration models
|       |-- ingest/
|       |   |-- capture.py      # LaMAR session loading
|       |   |-- sequences.py    # Session enumeration
|       |-- sampling/
|       |   |-- frame_sampler.py # FPS-based subsampling
|       |-- reconstruct/
|       |   |-- aggregate.py    # Multi-visit aggregation
|       |   |-- pipeline.py     # COLMAP wrapper
|       |-- evaluate/
|       |   |-- coverage.py     # Spatial coverage metric
|       |   |-- pose_accuracy.py # Pose error metric
|       |   |-- reprojection.py # Reprojection error metric
|       |-- report/
|       |   |-- generator.py    # JSON/Markdown reports
|       |-- runner/
|           |-- executor.py     # Pipeline orchestration
|-- tests/
|   |-- sfm_bench/              # Unit tests (placeholder)
|-- data/                       # Dataset directory (not in repo)
|-- outputs/                    # Experiment outputs (not in repo)
|-- docs/                       # Additional documentation
```

---

## Dependencies

### Core Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| pycolmap | >= 3.10 | COLMAP Python bindings for reconstruction |
| pydantic | >= 2.0 | Configuration validation and serialization |
| typer | >= 0.9 | CLI framework |
| loguru | >= 0.7 | Logging with rich formatting |
| numpy | >= 1.24 | Numerical computing |
| scipy | >= 1.11 | Scientific computing (Umeyama alignment) |
| open3d | >= 0.18 | Point cloud loading and processing |
| pyyaml | >= 6.0 | YAML configuration parsing |

### Development Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| pytest | >= 7.0 | Testing framework |
| ruff | >= 0.1 | Linting and formatting |

### Optional Dependencies

| Package | Purpose |
|---------|---------|
| scantools | LaMAR official data loader (optional, fallback available) |

---

## Dataset Setup

### LaMAR Dataset

The framework is designed for the [LaMAR benchmark](https://lamar.ethz.ch/) dataset from ETH Zurich.

**Quick Download:**

```bash
# Use the included downloader
uv run python download_lamar_dataset.py

# Or download manually from:
# https://cvg-data.inf.ethz.ch/lamar/
```

**Dataset Structure:**

```
datasets/lamar/benchmark/
|-- CAB/
|   |-- sessions/
|       |-- map/                    # Mapping session
|       |   |-- images/
|       |   |-- trajectories/
|       |-- query_phone/            # Phone query session
|       |-- query_hololens/         # HoloLens query session
|-- HGE/
|   |-- sessions/
|       |-- ...
|-- LIN/
    |-- sessions/
        |-- ...
```

**Available Locations:**

| Location | Description | Size (Benchmark) |
|----------|-------------|------------------|
| CAB | ETH Zurich main building interior | ~6 GB |
| HGE | Geology building | ~7 GB |
| LIN | Lindenhof area | ~7 GB |

---

## Module Validation

Each module includes a validation block (`if __name__ == "__main__"`) for standalone testing:

```bash
# Test configuration models
uv run python -m sfm_bench.config

# Test frame sampling
uv run python -m sfm_bench.sampling.frame_sampler

# Test coverage computation
uv run python -m sfm_bench.evaluate.coverage

# Test pose accuracy
uv run python -m sfm_bench.evaluate.pose_accuracy

# Test report generation
uv run python -m sfm_bench.report.generator
```

---

## API Reference

### Configuration Models

```python
from sfm_bench.config import (
    Location,           # Enum: CAB, HGE, LIN
    SamplingConfig,     # fps_target or skip_frames
    SessionRef,         # location + session_id
    VisitConfig,        # session + sampling
    ReconstructConfig,  # COLMAP parameters
    MetricsConfig,      # Which metrics to compute
    ExperimentConfig,   # Complete experiment specification
)
```

### Data Classes

```python
from sfm_bench.ingest.capture import (
    FrameInfo,    # timestamp, image_path, sensor_id, pose_gt
    SessionData,  # session_id, location, frames, sensors
)

from sfm_bench.sampling.frame_sampler import (
    SampledSession,  # original, frames, sampling_config
)

from sfm_bench.reconstruct.aggregate import (
    AggregatedVisits,  # sessions, images_dir, total_frames, frame_mapping
)

from sfm_bench.reconstruct.pipeline import (
    ReconstructionResult,  # sparse_dir, num_registered_images, num_points3d, ...
)
```

### Result Classes

```python
from sfm_bench.evaluate.coverage import CoverageResult
from sfm_bench.evaluate.pose_accuracy import PoseAccuracyResult
from sfm_bench.evaluate.reprojection import ReprojectionResult
from sfm_bench.report.generator import ExperimentResults
from sfm_bench.runner.executor import ExecutorResult
```

### Main Entry Points

```python
# Run complete experiment
from sfm_bench.runner.executor import run_experiment

result = run_experiment(
    config=experiment_config,
    data_dir=Path("data"),
    output_dir=Path("outputs")
)
```

---

## Contributing

### Development Setup

```bash
# Install dev dependencies
uv sync --extra dev

# Run linting
uv run ruff check src/

# Run tests
uv run pytest tests/
```

### Code Style

- Follow existing patterns in the codebase
- Use type hints for all function signatures
- Include docstrings with sample input/output
- Add validation blocks to new modules
- Keep modules under 500 lines

### Adding New Metrics

1. Create module in `src/sfm_bench/evaluate/`
2. Define result dataclass
3. Implement computation function
4. Add validation block
5. Integrate with executor and report generator

---

## License

MIT License

---

## Citation

If you use this framework, please cite the LaMAR dataset:

```bibtex
@inproceedings{sarlin2022lamar,
  title={{LaMAR}: Benchmarking Localization and Mapping for Augmented Reality},
  author={Sarlin, Paul-Edouard and Trulls, Eduard and Pollefeys, Marc and Hosang, Jan and Lynen, Simon},
  booktitle={ECCV},
  year={2022}
}
```

---

## Acknowledgments

- [COLMAP](https://colmap.github.io/) - Structure-from-Motion pipeline
- [LaMAR Benchmark](https://lamar.ethz.ch/) - Dataset and evaluation framework
- [ETH Zurich CVG Lab](https://cvg.ethz.ch/) - LaMAR dataset hosting
