"""SCADA shard intake, slot masking, and causal window slicing subpackage."""

from .contracts import (
    IntakePolicy,
    IntakeValidationError,
    IntakeWindowReport,
    MaskedSlotRecord,
    MicroBatchSlice,
    ScadaSlotSample,
)
from .service import NacelleIntakeService

__all__ = [
    "IntakePolicy",
    "IntakeValidationError",
    "IntakeWindowReport",
    "MaskedSlotRecord",
    "MicroBatchSlice",
    "NacelleIntakeService",
    "ScadaSlotSample",
]
