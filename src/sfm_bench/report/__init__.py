"""Report generation module.

Provides functions to generate JSON and Markdown reports
from experiment results.
"""

from sfm_bench.report.generator import (
    ExperimentResults,
    generate_markdown_report,
    save_results_json,
)

__all__ = ["ExperimentResults", "save_results_json", "generate_markdown_report"]
