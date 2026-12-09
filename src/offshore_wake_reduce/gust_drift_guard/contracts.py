"""Contracts for gust anomaly gating, shard trust weighting, and version fencing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


class DriftGuardError(ValueError):
    """Raised when gust drift guard configuration or calibration fence is violated."""


@dataclass(frozen=True)
class DriftFenceConfig:
    """Configuration governing gust z-score attenuation and calibration version fences."""

    active_calib_version: str = "cal-v1.0.0"
    active_epoch_id: int = 1
    gust_z_threshold: float = 3.5
    gust_min_weight: float = 0.15
    extreme_score_clamp: float = 700.0
    max_cutoff_ts_ms: int | None = None
    strict_version_raise: bool = False

    def validate(self) -> None:
        if not self.active_calib_version.strip():
            raise DriftGuardError("active_calib_version must be non-empty")
        if self.active_epoch_id <= 0:
            raise DriftGuardError("active_epoch_id must be positive")
        if self.gust_z_threshold <= 0.0:
            raise DriftGuardError("gust_z_threshold must be positive")
        if not (0.0 < self.gust_min_weight <= 1.0):
            raise DriftGuardError("gust_min_weight must be in (0.0, 1.0]")
        if self.extreme_score_clamp <= 0.0:
            raise DriftGuardError("extreme_score_clamp must be positive")


@dataclass(frozen=True)
class ShardGuardResult:
    """Per-shard evaluation verdict emitted by the gust drift guard."""

    shard_id: str
    accepted: bool
    reason: str
    calib_version: str
    gust_z_score: float
    assigned_scale: float
    is_outlier: bool


@dataclass(frozen=True)
class GustBatchReport:
    """Aggregated drift-guard summary across a collection of shards."""

    active_calib_version: str
    active_epoch_id: int
    shard_results: Tuple[ShardGuardResult, ...]
    shard_scales: Dict[str, float] = field(default_factory=dict)
    normalized_trust: Dict[str, float] = field(default_factory=dict)
    rejected_shards: Tuple[str, ...] = field(default_factory=tuple)
    outlier_shards: Tuple[str, ...] = field(default_factory=tuple)
