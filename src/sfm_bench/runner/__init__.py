"""Experiment runner module.

Provides the main executor that orchestrates the full pipeline:
ingest -> sample -> aggregate -> reconstruct -> evaluate -> report
"""

from sfm_bench.runner.executor import ExecutorResult, run_experiment

__all__ = ["ExecutorResult", "run_experiment"]
