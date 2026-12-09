"""Deterministic multi-turbine shard reduction and compensated summation subpackage."""

from .contracts import (
    CompensatedScalar,
    ShardReduceError,
    ShardReductionVector,
    TurbineSlotAggregate,
)
from .service import TurbineShardReducer

__all__ = [
    "CompensatedScalar",
    "ShardReduceError",
    "ShardReductionVector",
    "TurbineShardReducer",
    "TurbineSlotAggregate",
]
