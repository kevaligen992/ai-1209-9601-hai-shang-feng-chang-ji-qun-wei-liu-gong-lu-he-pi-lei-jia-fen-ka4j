"""Contracts for masked wake turbulence normalization and moment statistics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


class WakeNormError(ValueError):
    """Raised when wake normalization parameters or frame contracts are invalid."""


@dataclass(frozen=True)
class WakeScaleConfig:
    """Calibration-bound configuration for masked wake feature scaling."""

    calib_version: str = "cal-v1.0.0"
    scale_factor: float = 1.0
    offset_kw: float = 0.0
    min_variance_floor: float = 1e-9
    softmax_temp: float = 1.25
    turbulence_gain: float = 8.0
    max_exp_shift_clamp: float = 700.0

    def validate(self) -> None:
        if not self.calib_version.strip():
            raise WakeNormError("calib_version must be non-empty")
        if self.min_variance_floor < 0.0:
            raise WakeNormError("min_variance_floor must be non-negative")
        if self.softmax_temp <= 0.0:
            raise WakeNormError("softmax_temp must be positive")
        if self.scale_factor <= 0.0:
            raise WakeNormError("scale_factor must be positive")


@dataclass(frozen=True)
class MomentBucket:
    """Shifted-origin weighted first/second moment accumulator for exact shard merge."""

    calib_version: str
    active_count: int
    weight_sum: float
    weight_comp: float
    power_anchor: float
    power_delta_sum: float
    power_delta_comp: float
    power_m2: float
    power_m2_comp: float
    wind_anchor: float
    wind_delta_sum: float
    wind_delta_comp: float
    wind_m2: float
    wind_m2_comp: float


@dataclass(frozen=True)
class WakeScaleStats:
    """Resolved population moments with explicit zero-variance and empty-bucket flags."""

    calib_version: str
    active_count: int
    total_weight: float
    mean_power_kw: float
    var_power_kw: float
    std_power_kw: float
    mean_wind_mps: float
    var_wind_mps: float
    std_wind_mps: float
    zero_variance_fallback: bool
    empty_bucket: bool


@dataclass(frozen=True)
class NormalizedWakeSlot:
    """Normalized aerodynamic slot feature vector with strict zeroing on masked slots."""

    turbine_id: str
    shard_id: str
    slot_index: int
    timestamp_ms: int
    norm_power: float
    norm_wind: float
    wake_confidence: float
    turbulence_intensity: float
    yaw_error_deg: float
    effective_weight: float
    is_masked: bool
    calib_version: str

    def canonical_key(self) -> Tuple[int, str, str, int]:
        return (self.timestamp_ms, self.turbine_id, self.shard_id, self.slot_index)


@dataclass(frozen=True)
class NormalizedWakeFrame:
    """Batch of normalized wake slots coupled with resolved moment statistics."""

    frame_id: str
    calib_version: str
    slots: Tuple[NormalizedWakeSlot, ...]
    stats: WakeScaleStats
    confidence_sum: float
