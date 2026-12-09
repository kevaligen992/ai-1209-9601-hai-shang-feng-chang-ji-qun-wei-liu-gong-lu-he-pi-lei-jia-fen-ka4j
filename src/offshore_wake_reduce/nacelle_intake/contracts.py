"""Data contracts for SCADA turbine telemetry ingestion and slot masking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


class IntakeValidationError(ValueError):
    """Raised when an incoming SCADA frame violates structural constraints."""


@dataclass(frozen=True)
class IntakePolicy:
    """Configuration governing causal gating, sentinel filtering, and slicing."""

    farm_id: str = "NORTH-ARRAY-04"
    calib_version: str = "cal-v1.0.0"
    micro_batch_size: int = 4
    sentinel_power_kw: float = -9999.0
    max_wind_mps: float = 75.0
    min_wind_mps: float = 0.0
    max_yaw_abs_deg: float = 180.0
    cutoff_ts_ms: int | None = None
    window_span_ms: int | None = None
    strict_future_reject: bool = False

    def validate(self) -> None:
        if self.micro_batch_size <= 0:
            raise IntakeValidationError("micro_batch_size must be positive")
        if self.max_wind_mps <= self.min_wind_mps:
            raise IntakeValidationError("max_wind_mps must exceed min_wind_mps")
        if self.max_yaw_abs_deg <= 0.0:
            raise IntakeValidationError("max_yaw_abs_deg must be positive")
        if self.window_span_ms is not None and self.window_span_ms <= 0:
            raise IntakeValidationError("window_span_ms must be positive when set")


@dataclass(frozen=True)
class ScadaSlotSample:
    """Raw single-slot SCADA reading from an offshore wind turbine nacelle."""

    turbine_id: str
    shard_id: str
    slot_index: int
    timestamp_ms: int
    wind_speed_mps: float
    active_power_kw: float
    turbulence_intensity: float
    yaw_error_deg: float
    slot_active: bool = True
    is_padding: bool = False
    calib_version: str = "cal-v1.0.0"
    slot_weight: float = 1.0

    def canonical_key(self) -> Tuple[int, str, str, int]:
        return (self.timestamp_ms, self.turbine_id, self.shard_id, self.slot_index)


@dataclass(frozen=True)
class MaskedSlotRecord:
    """Sanitized and masked telemetry slot prepared for wake normalization."""

    turbine_id: str
    shard_id: str
    slot_index: int
    timestamp_ms: int
    wind_speed_mps: float
    active_power_kw: float
    turbulence_intensity: float
    yaw_error_deg: float
    effective_weight: float
    is_masked: bool
    mask_reason: str
    calib_version: str

    def canonical_key(self) -> Tuple[int, str, str, int]:
        return (self.timestamp_ms, self.turbine_id, self.shard_id, self.slot_index)


@dataclass(frozen=True)
class MicroBatchSlice:
    """Deterministic micro-batch slice containing masked SCADA slot records."""

    batch_index: int
    farm_id: str
    calib_version: str
    cutoff_ts_ms: int | None
    records: Tuple[MaskedSlotRecord, ...]
    active_count: int
    masked_count: int
    total_weight: float


@dataclass(frozen=True)
class IntakeWindowReport:
    """Summary metrics produced after ingesting and gating a SCADA frame stream."""

    farm_id: str
    calib_version: str
    total_received: int
    accepted_active: int
    masked_slots: int
    future_gated: int
    stale_window_gated: int
    reasons: dict[str, int] = field(default_factory=dict)
