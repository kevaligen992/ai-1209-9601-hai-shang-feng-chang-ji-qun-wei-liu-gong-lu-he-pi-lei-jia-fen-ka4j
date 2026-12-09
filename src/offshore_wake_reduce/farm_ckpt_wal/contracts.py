"""Contracts for SQLite WAL checkpoints, calibration rules, and atomic commits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

from offshore_wake_reduce.yaw_accum_step.contracts import YawParamState


class CheckpointWalError(RuntimeError):
    """Base error for SQLite WAL checkpoint and calibration ledger operations."""


class OptimisticLockConflictError(CheckpointWalError):
    """Raised when expected_lock_rev does not match persisted checkpoint revision."""


class StaleCalibrationCommitError(CheckpointWalError):
    """Raised when a commit targets a superseded calibration version or epoch."""


@dataclass(frozen=True)
class CalibrationRule:
    """Persisted power-curve and optimization rule version record."""

    farm_id: str
    calib_version: str
    scale_factor: float = 1.0
    offset_kw: float = 0.0
    learning_rate: float = 0.025
    is_active: bool = True
    created_ts_ms: int = 0


@dataclass(frozen=True)
class CheckpointSnapshot:
    """Persisted parameter checkpoint and optimistic lock state."""

    farm_id: str
    calib_version: str
    epoch_id: int
    lock_rev: int
    step_count: int
    weights: Tuple[float, float, float, float]
    velocity: Tuple[float, float, float, float]
    total_weight: float
    updated_ts_ms: int

    def to_yaw_state(self) -> YawParamState:
        return YawParamState(
            calib_version=self.calib_version,
            epoch_id=self.epoch_id,
            step_count=self.step_count,
            weights=self.weights,
            velocity=self.velocity,
        )


@dataclass(frozen=True)
class ShardCommitRequest:
    """Atomic shard step commit payload guarded by lock revision and idempotency key."""

    farm_id: str
    idempotency_key: str
    shard_id: str
    calib_version: str
    epoch_id: int
    expected_lock_rev: int
    next_state: YawParamState
    delta_weights: Tuple[float, float, float, float]
    applied_weight: float
    committed_ts_ms: int


@dataclass(frozen=True)
class ShardCommitReceipt:
    """Result of an atomic shard checkpoint commit (or idempotent replay)."""

    farm_id: str
    idempotency_key: str
    shard_id: str
    calib_version: str
    epoch_id: int
    lock_rev: int
    step_count: int
    deduplicated: bool
    weights: Tuple[float, float, float, float]


@dataclass(frozen=True)
class RetractionReceipt:
    """Result of reversing a previously committed late/invalid shard."""

    farm_id: str
    idempotency_key: str
    shard_id: str
    calib_version: str
    new_lock_rev: int
    reverted_delta: Tuple[float, float, float, float]
    restored_weights: Tuple[float, float, float, float]


@dataclass(frozen=True)
class RollbackSnapshot:
    """Result of rolling back to an earlier calibration version with epoch isolation."""

    farm_id: str
    previous_calib_version: str
    restored_rule: CalibrationRule
    checkpoint: CheckpointSnapshot
    invalidated_commits: int
