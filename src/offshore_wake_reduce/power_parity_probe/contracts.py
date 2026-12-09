"""Contracts for multi-topology batch parity checks and memory probes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


class ParityProbeError(AssertionError):
    """Raised when topology parity or memory bounds fail validation."""


@dataclass(frozen=True)
class ParityProbeConfig:
    """Configuration for batch parity verification and memory scaling checks."""

    calib_version: str = "cal-v1.0.0"
    micro_batch_size: int = 4
    abs_tol: float = 1e-11
    shuffle_seed: int = 42
    max_growth_factor: float = 3.5

    def validate(self) -> None:
        if self.micro_batch_size <= 0:
            raise ParityProbeError("micro_batch_size must be positive")
        if self.abs_tol <= 0.0:
            raise ParityProbeError("abs_tol must be positive")
        if self.max_growth_factor <= 1.0:
            raise ParityProbeError("max_growth_factor must exceed 1.0")


@dataclass(frozen=True)
class TopologyRunResult:
    """Reduced output and updated model weights for one execution topology."""

    topology_name: str
    active_count: int
    masked_count: int
    total_weight: float
    reduced_power_sum: float
    reduced_yaw_sum: float
    final_weights: Tuple[float, float, float, float]


@dataclass(frozen=True)
class ParityComparisonReport:
    """Comparison summary across single, micro, full, shuffled, sharded, and padded runs."""

    passed: bool
    baseline_topology: str
    max_power_diff: float
    max_weight_diff: float
    padding_zero_verified: bool
    runs: Tuple[TopologyRunResult, ...]


@dataclass(frozen=True)
class MemoryScaleProbeReport:
    """Peak memory scaling summary measured with Python tracemalloc."""

    small_n: int
    large_n: int
    small_peak_bytes: int
    large_peak_bytes: int
    growth_ratio: float
    linear_bounded: bool
    elapsed_ms: float
