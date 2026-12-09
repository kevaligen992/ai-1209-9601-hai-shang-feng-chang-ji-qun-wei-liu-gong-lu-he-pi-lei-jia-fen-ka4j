"""Contracts for yaw-misalignment gradient accumulation and model parameter updates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from offshore_wake_reduce.turbine_shard_sum.contracts import CompensatedScalar


class YawAccumError(ValueError):
    """Raised when yaw gradient accumulation encounters version or epoch mismatch."""


@dataclass(frozen=True)
class YawAccumConfig:
    """Hyperparameters and calibration epoch metadata for yaw parameter updates."""

    calib_version: str = "cal-v1.0.0"
    learning_rate: float = 0.025
    grad_clip_norm: float = 4.0
    yaw_decay: float = 0.001
    momentum: float = 0.2
    epoch_id: int = 1

    def validate(self) -> None:
        if not self.calib_version.strip():
            raise YawAccumError("calib_version must be non-empty")
        if self.learning_rate <= 0.0:
            raise YawAccumError("learning_rate must be positive")
        if self.grad_clip_norm <= 0.0:
            raise YawAccumError("grad_clip_norm must be positive")
        if self.yaw_decay < 0.0:
            raise YawAccumError("yaw_decay must be non-negative")
        if not (0.0 <= self.momentum < 1.0):
            raise YawAccumError("momentum must be in [0.0, 1.0)")
        if self.epoch_id <= 0:
            raise YawAccumError("epoch_id must be positive")


@dataclass(frozen=True)
class YawParamState:
    """Immutable 4-parameter aerodynamic yaw surrogate state."""

    calib_version: str
    epoch_id: int
    step_count: int
    weights: Tuple[float, float, float, float] = (0.45, 0.30, -0.15, -0.25)
    velocity: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class YawGradientBuffer:
    """Compensated gradient accumulator across micro-batches within one step epoch."""

    calib_version: str
    epoch_id: int
    active_count: int
    weight_sum: CompensatedScalar
    grad_power: CompensatedScalar
    grad_wind: CompensatedScalar
    grad_turbulence: CompensatedScalar
    grad_yaw: CompensatedScalar

    def mean_gradient_tuple(self) -> Tuple[float, float, float, float]:
        w = self.weight_sum.value
        if self.active_count == 0 or w <= 0.0:
            return (0.0, 0.0, 0.0, 0.0)
        return (
            self.grad_power.value / w,
            self.grad_wind.value / w,
            self.grad_turbulence.value / w,
            self.grad_yaw.value / w,
        )


@dataclass(frozen=True)
class YawStepReceipt:
    """Audit summary emitted by a single yaw parameter optimization step."""

    calib_version: str
    epoch_id: int
    prev_step: int
    next_step: int
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    skipped_empty: bool
    applied_weight: float
    updated_weights: Tuple[float, float, float, float]
