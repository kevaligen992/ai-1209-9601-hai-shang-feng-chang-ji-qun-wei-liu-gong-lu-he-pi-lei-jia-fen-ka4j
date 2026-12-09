"""Contracts for order-invariant shard reduction and compensated float arithmetic."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


class ShardReduceError(ValueError):
    """Raised when shard reduction inputs have mismatched calibration or invalid weights."""


@dataclass(frozen=True)
class CompensatedScalar:
    """Two-component float pair (primary, residual) preserving extended mantissa precision."""

    hi: float = 0.0
    lo: float = 0.0

    @property
    def value(self) -> float:
        return self.hi + self.lo

    def add(self, x: float) -> "CompensatedScalar":
        total = self.hi + x
        if abs(self.hi) >= abs(x):
            err = (self.hi - total) + x
        else:
            err = (x - total) + self.hi
        return CompensatedScalar(hi=total, lo=self.lo + err)

    def merge(self, other: "CompensatedScalar") -> "CompensatedScalar":
        step = self.add(other.hi)
        return CompensatedScalar(hi=step.hi, lo=step.lo + other.lo)

    def subtract(self, other: "CompensatedScalar") -> "CompensatedScalar":
        step = self.add(-other.hi)
        return CompensatedScalar(hi=step.hi, lo=step.lo - other.lo)


@dataclass(frozen=True)
class TurbineSlotAggregate:
    """Streaming O(1) per-turbine accumulator summary."""

    turbine_id: str
    active_count: int
    weight_sum: CompensatedScalar
    power_sum: CompensatedScalar
    yaw_sum: CompensatedScalar

    @property
    def mean_norm_power(self) -> float:
        w = self.weight_sum.value
        return self.power_sum.value / w if w > 0.0 else 0.0

    @property
    def mean_yaw_error(self) -> float:
        w = self.weight_sum.value
        return self.yaw_sum.value / w if w > 0.0 else 0.0


@dataclass(frozen=True)
class ShardReductionVector:
    """Reduced multi-turbine shard vector with compensated residual components."""

    shard_id: str
    calib_version: str
    active_count: int
    masked_count: int
    weight_sum: CompensatedScalar
    norm_power_sum: CompensatedScalar
    norm_wind_sum: CompensatedScalar
    turbulence_flux_sum: CompensatedScalar
    yaw_torque_sum: CompensatedScalar
    turbine_keys: Tuple[str, ...] = field(default_factory=tuple)

    def as_float_tuple(self) -> Tuple[float, float, float, float, float]:
        return (
            self.norm_power_sum.value,
            self.norm_wind_sum.value,
            self.turbulence_flux_sum.value,
            self.yaw_torque_sum.value,
            self.weight_sum.value,
        )
