"""Command-line interface for SfM benchmarking.

This module provides the Typer CLI for running experiments, listing
available sessions, and generating reports.

Documentation:
    - Typer: https://typer.tiangolo.com/
    - COLMAP CLI: https://colmap.github.io/cli.html

Sample input:
    uv run sfm-bench run --name "cab_5fps" --location CAB --fps 5

Expected output:
    Experiment runs and outputs results to outputs/{experiment_id}/
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from loguru import logger

from sfm_bench.config import (
    ExperimentConfig,
    Location,
    MetricsConfig,
    ReconstructConfig,
    SamplingConfig,
    SessionRef,
    VisitConfig,
    load_batch_config,
)

app = typer.Typer(
    name="sfm-bench",
    help="SfM Benchmarking: Assess FPS and visit count impact on 3D reconstruction",
    no_args_is_help=True,
)


@app.command()
def run(
    name: Annotated[str, typer.Option("--name", "-n", help="Experiment name")],
    location: Annotated[Location, typer.Option("--location", "-l", help="LaMAR location")],
    # Two ways to specify visits
    sessions: Annotated[
        list[str] | None, typer.Option("--session", "-s", help="Explicit session IDs")
    ] = None,
    num_visits: Annotated[
        int | None, typer.Option("--num-visits", "-v", help="Number of visits (auto-selects sessions)")
    ] = None,
    # FPS control
    fps: Annotated[
        float | None, typer.Option("--fps", help="Target FPS (subsamples frames)")
    ] = None,
    skip_frames: Annotated[
        int | None, typer.Option("--skip", help="Skip every N frames")
    ] = None,
    # Reconstruction params
    matcher: Annotated[
        str, typer.Option("--matcher", "-m", help="Matching strategy: sequential, exhaustive, vocab_tree")
    ] = "sequential",
    sequential_overlap: Annotated[
        int, typer.Option("--overlap", help="Sequential matcher frame overlap")
    ] = 10,
    loop_detection: Annotated[
        bool, typer.Option("--loop/--no-loop", help="Enable loop detection")
    ] = True,
    # Metrics params
    voxel_size: Annotated[
        float, typer.Option("--voxel", help="Coverage voxel size in meters")
    ] = 0.1,
    # Paths
    output_dir: Annotated[
        Path, typer.Option("--output", "-o", help="Output directory")
    ] = Path("outputs"),
    data_dir: Annotated[
        Path, typer.Option("--data", "-d", help="LaMAR benchmark directory")
    ] = Path("datasets/lamar/benchmark"),
    # Control
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print config without running")
    ] = False,
) -> None:
    """Run a single reconstruction experiment."""
    from sfm_bench.ingest.sequences import list_sessions as list_available_sessions
    from sfm_bench.runner.executor import run_experiment

    # Validate session specification
    if sessions is not None and num_visits is not None:
        raise typer.BadParameter("Use --session OR --num-visits, not both")

    # Resolve sessions
    if num_visits is not None:
        location_dir = data_dir / location.value
        if not location_dir.exists():
            raise typer.BadParameter(f"Location directory not found: {location_dir}")

        available = list_available_sessions(location_dir)
        if num_visits > len(available):
            raise typer.BadParameter(
                f"Requested {num_visits} visits but {location.value} has {len(available)} sessions: {available}"
            )
        session_ids = available[:num_visits]
        logger.info(f"Auto-selected {num_visits} sessions: {session_ids}")
    elif sessions is not None:
        session_ids = sessions
    else:
        session_ids = ["map"]  # Default: single mapping session

    # Build sampling config
    sampling = None
    if fps is not None or skip_frames is not None:
        if fps is not None and skip_frames is not None:
            raise typer.BadParameter("Use --fps OR --skip, not both")
        sampling = SamplingConfig(fps_target=fps, skip_frames=skip_frames)

    # Build visits
    visits = [
        VisitConfig(
            session=SessionRef(location=location, session_id=sid),
            sampling=sampling,
        )
        for sid in session_ids
    ]

    # Build full config
    config = ExperimentConfig(
        name=name,
        visits=visits,
        reconstruct=ReconstructConfig(
            matcher=matcher,
            sequential_overlap=sequential_overlap,
            loop_detection=loop_detection,
            use_gpu=False,
        ),
        metrics=MetricsConfig(coverage_voxel_size_m=voxel_size),
    )

    # Print config summary
    typer.echo(config.summary())
    typer.echo(f"Experiment ID: {config.experiment_id()}")

    if dry_run:
        typer.echo("\n[Dry run - not executing]")
        typer.echo(config.model_dump_json(indent=2))
        return

    # Run experiment
    typer.echo("\nStarting experiment...")
    result = run_experiment(config, data_dir=data_dir, output_dir=output_dir)

    if result.success:
        typer.echo(f"\nExperiment completed successfully!")
        typer.echo(f"Results: {result.output_path / 'results.json'}")
        typer.echo(f"Report: {result.output_path / 'report.md'}")
    else:
        typer.echo(f"\nExperiment failed: {result.error_message}", err=True)
        raise typer.Exit(1)


@app.command("list-available")
def list_available(
    location: Annotated[Location, typer.Argument(help="LaMAR location")],
    data_dir: Annotated[
        Path, typer.Option("--data", "-d", help="LaMAR benchmark directory")
    ] = Path("datasets/lamar/benchmark"),
) -> None:
    """List available sessions for a location."""
    from sfm_bench.ingest.sequences import list_sessions

    location_dir = data_dir / location.value
    if not location_dir.exists():
        typer.echo(f"Error: Location directory not found: {location_dir}", err=True)
        raise typer.Exit(1)

    sessions = list_sessions(location_dir)

    typer.echo(f"Available sessions in {location.value}:")
    for i, session in enumerate(sessions, 1):
        typer.echo(f"  {i}. {session}")


@app.command()
def batch(
    config_file: Annotated[Path, typer.Argument(help="YAML file with experiment configs")],
    output_dir: Annotated[
        Path, typer.Option("--output", "-o", help="Output directory")
    ] = Path("outputs"),
    data_dir: Annotated[
        Path, typer.Option("--data", "-d", help="LaMAR benchmark directory")
    ] = Path("datasets/lamar/benchmark"),
    continue_on_error: Annotated[
        bool, typer.Option("--continue", "-c", help="Continue on experiment failure")
    ] = False,
) -> None:
    """Run multiple experiments from a YAML config file."""
    from sfm_bench.runner.executor import run_experiment

    if not config_file.exists():
        typer.echo(f"Error: Config file not found: {config_file}", err=True)
        raise typer.Exit(1)

    configs = load_batch_config(config_file)
    typer.echo(f"Loaded {len(configs)} experiments from {config_file}")

    results = []
    for i, config in enumerate(configs, 1):
        typer.echo(f"\n{'='*60}")
        typer.echo(f"Experiment {i}/{len(configs)}: {config.name}")
        typer.echo(f"{'='*60}")

        result = run_experiment(config, data_dir=data_dir, output_dir=output_dir)
        results.append((config.name, result.success, result.output_path))

        if not result.success and not continue_on_error:
            typer.echo(f"Stopping due to failure: {result.error_message}", err=True)
            break

    # Summary
    typer.echo(f"\n{'='*60}")
    typer.echo("BATCH SUMMARY")
    typer.echo(f"{'='*60}")
    succeeded = sum(1 for _, success, _ in results if success)
    typer.echo(f"Completed: {succeeded}/{len(results)}")
    for name, success, path in results:
        status = "OK" if success else "FAILED"
        typer.echo(f"  [{status}] {name}: {path}")


@app.command()
def report(
    experiment_dir: Annotated[Path, typer.Argument(help="Experiment output directory")],
    format: Annotated[
        str, typer.Option("--format", "-f", help="Output format: markdown, json")
    ] = "markdown",
) -> None:
    """Regenerate report from completed experiment results."""
    import json

    from sfm_bench.report.generator import (
        ExperimentResults,
        generate_markdown_report,
        save_results_json,
    )

    results_file = experiment_dir / "results.json"
    if not results_file.exists():
        typer.echo(f"Error: Results file not found: {results_file}", err=True)
        raise typer.Exit(1)

    # Load existing results
    with open(results_file) as f:
        data = json.load(f)

    typer.echo(f"Loaded results from {results_file}")

    if format == "markdown":
        report_path = experiment_dir / "report.md"
        # Note: Full regeneration requires loading ExperimentResults
        # For now, just echo that the report exists
        if report_path.exists():
            typer.echo(f"Report exists at: {report_path}")
        else:
            typer.echo("Report generation requires full results object")
    elif format == "json":
        typer.echo(json.dumps(data, indent=2))
    else:
        typer.echo(f"Unknown format: {format}", err=True)
        raise typer.Exit(1)


@app.callback()
def main(
    verbose: Annotated[
        bool, typer.Option("--verbose", "-V", help="Enable verbose logging")
    ] = False,
) -> None:
    """SfM Benchmarking CLI."""
    import sys

    # Configure loguru
    logger.remove()
    if verbose:
        logger.add(sys.stderr, level="DEBUG")
    else:
        logger.add(sys.stderr, level="INFO", format="{message}")


if __name__ == "__main__":
    app()
