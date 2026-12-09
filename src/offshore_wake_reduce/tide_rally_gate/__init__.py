"""Tide rally gate: durable shard assembly, batch barriers, and settlement adjudication."""

from .contracts import (
    BATCH_SETTLED,
    BATCH_WAITING,
    SHARD_DUPLICATE,
    SHARD_RECEIVED,
    BatchAssemblyState,
    BatchManifestConflictError,
    BatchSettlementReceipt,
    ShardIntakeReceipt,
    ShardManifest,
    ShardManifestConflictError,
    TideRallyError,
)
from .gate import TideRallyGateService
from .service import TideRallyStore, canonical_payload_hash

__all__ = [
    "BATCH_SETTLED",
    "BATCH_WAITING",
    "SHARD_DUPLICATE",
    "SHARD_RECEIVED",
    "BatchAssemblyState",
    "BatchManifestConflictError",
    "BatchSettlementReceipt",
    "ShardIntakeReceipt",
    "ShardManifest",
    "ShardManifestConflictError",
    "TideRallyError",
    "TideRallyGateService",
    "TideRallyStore",
    "canonical_payload_hash",
]
