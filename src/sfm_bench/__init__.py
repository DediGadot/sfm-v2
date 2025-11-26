"""SfM Benchmarking: Assess FPS and visit count impact on 3D reconstruction.

This package provides tools to run experiments measuring how frame rate (FPS)
and number of visits to a space impact 3D map coverage and accuracy using
COLMAP and the LaMAR dataset.

Modules:
    config: Pydantic configuration models
    cli: Typer command-line interface
    ingest: LaMAR data loading
    sampling: FPS subsampling
    reconstruct: COLMAP reconstruction pipeline
    evaluate: Metrics computation (coverage, pose accuracy, reprojection)
    report: JSON and Markdown report generation
    runner: Experiment orchestration
"""

__version__ = "0.1.0"
