"""Frame sampling module for FPS control.

Provides functions to subsample frames from sessions to simulate
different capture frame rates.
"""

from sfm_bench.sampling.frame_sampler import (
    SampledSession,
    prepare_sampled_images,
    subsample_session,
)

__all__ = ["SampledSession", "subsample_session", "prepare_sampled_images"]
