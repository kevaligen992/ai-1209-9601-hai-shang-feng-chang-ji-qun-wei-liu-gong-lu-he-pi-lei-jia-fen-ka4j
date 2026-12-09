"""Contracts for durable shard assembly, batch barriers, and settlement adjudication."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple


class TideRallyError(ValueError):
    """Base error for shard rally assembly and batch barrier operations."""


class ShardManifestConflictError(TideRallyError):
    """Raised when a retried shard carries a payload inconsistent with its first receipt."""


class BatchManifestConflictError(TideRallyError):
    """Raised when batch declarations (shard set / lane / dependency) disagree across shards."""


# Settlement lifecycle stored in the durable rally tables.
BATCH_WAITING = "WAITING"
BATCH_SETTLED = "SETTLED"

# Per-shard intake lifecycle.
SHARD_RECEIVED = "RECEIVED"
SHARD_DUPLICATE = "DUPLICATE"


@dataclass(frozen=True)
class ShardManifest:
    """Declaration of the reporting round (batch) a shard belongs to.

    A batch is fully assembled once ``len(received_shard_ids) == expected_shard_count``
    (or every id in ``expected_shard_ids`` has arrived when the explicit set is given).
    """

    batch_id: str
    farm_id: str
    expected_shard_count: int
    round_seq: int = 0
    settle_lane: str = ""
    expected_shard_ids: Tuple[str, ...] = field(default_factory=tuple)
    depends_on_batch_ids: Tuple[str, ...] = field(default_factory=tuple)
    cutoff_ts_ms: int | None = None

    def effective_lane(self) -> str:
        return self.settle_lane or self.farm_id

    def validate(self) -> None:
        if not self.batch_id.strip():
            raise TideRallyError("batch_id must be non-empty")
        if not self.farm_id.strip():
            raise TideRallyError("farm_id must be non-empty")
        if self.expected_shard_count <= 0:
            raise TideRallyError("expected_shard_count must be positive")
        if self.expected_shard_ids and len(set(self.expected_shard_ids)) != len(self.expected_shard_ids):
            raise TideRallyError("expected_shard_ids must not contain duplicates")
        if self.expected_shard_ids and self.expected_shard_count != len(self.expected_shard_ids):
            raise TideRallyError("expected_shard_count must match len(expected_shard_ids) when both are given")
        if self.round_seq < 0:
            raise TideRallyError("round_seq must be non-negative")
        if any(not dep.strip() for dep in self.depends_on_batch_ids):
            raise TideRallyError("depends_on_batch_ids entries must be non-empty")
        if any(dep == self.batch_id for dep in self.depends_on_batch_ids):
            raise TideRallyError("a batch cannot depend on itself")


@dataclass(frozen=True)
class BatchAssemblyState:
    """Durable snapshot of a reporting batch's assembly progress."""

    manifest: ShardManifest
    status: str
    received_shard_ids: Tuple[str, ...]
    duplicate_attempts: int

    @property
    def is_complete(self) -> bool:
        if self.manifest.expected_shard_ids:
            return all(sid in self.received_shard_ids for sid in self.manifest.expected_shard_ids)
        return len(self.received_shard_ids) >= self.manifest.expected_shard_count

    @property
    def missing_shard_ids(self) -> Tuple[str, ...]:
        if self.manifest.expected_shard_ids:
            return tuple(sid for sid in self.manifest.expected_shard_ids if sid not in self.received_shard_ids)
        return tuple()


@dataclass(frozen=True)
class ShardIntakeReceipt:
    """Result of accepting (or deduplicating) one shard into the rally barrier."""

    farm_id: str
    batch_id: str
    shard_id: str
    idempotency_key: str
    intake_status: str
    duplicate_attempts: int
    received_shard_ids: Tuple[str, ...]
    expected_shard_count: int
    batch_complete: bool
    sample_count: int


@dataclass(frozen=True)
class BatchSettlementReceipt:
    """Adjudication outcome for one batch after a barrier sweep."""

    farm_id: str
    batch_id: str
    settle_lane: str
    round_seq: int
    status: str
    received_shard_ids: Tuple[str, ...]
    missing_shard_ids: Tuple[str, ...]
    blocked_by_batch_ids: Tuple[str, ...] = field(default_factory=tuple)
    lock_rev: Optional[int] = None
    step_count: Optional[int] = None
    weights: Optional[Tuple[float, float, float, float]] = None
    applied_weight: Optional[float] = None
    settlement_idempotency_key: Optional[str] = None
    shard_commit_log_id: Optional[int] = None
