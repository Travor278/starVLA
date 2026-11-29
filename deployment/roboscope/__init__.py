# Copyright 2026 starVLA community. All rights reserved.
# Licensed under the MIT License.
"""Optional RoboScope Kit integration for StarVLA benchmark evaluation.

This package adapts StarVLA checkpoints (``baseframework`` +
``PolicyNormProcessor``) to the ``roboscope-kit`` ``Policy`` server contract
for benchmarks with measured RoboScope Kit performance evaluations:
LIBERO, RoboTwin, CALVIN, and RoboDojo.

``roboscope-kit`` is an optional dependency (requiring Python >= 3.11);
importing this package does not require ``roboscope-kit`` until the Policy
server or launcher is invoked.
"""

from deployment.roboscope.profiles import (
    BENCHMARK_PROFILES,
    ActionTransformSpec,
    BenchmarkProfile,
    get_benchmark_profile,
    list_supported_benchmarks,
)

__all__ = [
    "BENCHMARK_PROFILES",
    "ActionTransformSpec",
    "BenchmarkProfile",
    "get_benchmark_profile",
    "list_supported_benchmarks",
]
