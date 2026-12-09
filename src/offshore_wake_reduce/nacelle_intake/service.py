"""SCADA intake validation, causal watermark gating, and deterministic slicing."""

from __future__ import annotations

import math
from typing import Iterable, List, Sequence, Tuple

from .contracts import (
    IntakePolicy,
    IntakeValidationError,
    IntakeWindowReport,
    MaskedSlotRecord,
    MicroBatchSlice,
    ScadaSlotSample,
)


class NacelleIntakeService:
    """Normalizes raw SCADA streams into canonically ordered masked micro-batches."""

    def __init__(self, policy: IntakePolicy | None = None) -> None:
        self.policy = policy or IntakePolicy()
        self.policy.validate()

    def update_calib_version(self, calib_version: str) -> None:
        if not calib_version.strip():
            raise IntakeValidationError("calib_version must be non-empty")
        self.policy = IntakePolicy(
            farm_id=self.policy.farm_id,
            calib_version=calib_version,
            micro_batch_size=self.policy.micro_batch_size,
            sentinel_power_kw=self.policy.sentinel_power_kw,
            max_wind_mps=self.policy.max_wind_mps,
            min_wind_mps=self.policy.min_wind_mps,
            max_yaw_abs_deg=self.policy.max_yaw_abs_deg,
            cutoff_ts_ms=self.policy.cutoff_ts_ms,
            window_span_ms=self.policy.window_span_ms,
            strict_future_reject=self.policy.strict_future_reject,
        )

    def _classify_mask_reason(self, sample: ScadaSlotSample) -> str:
        if sample.is_padding:
            return "padding"
        if not sample.slot_active:
            return "curtailed_or_offline"
        if not (
            math.isfinite(sample.wind_speed_mps)
            and math.isfinite(sample.active_power_kw)
            and math.isfinite(sample.turbulence_intensity)
            and math.isfinite(sample.yaw_error_deg)
            and math.isfinite(sample.slot_weight)
        ):
            return "non_finite_sensor"
        if sample.active_power_kw <= self.policy.sentinel_power_kw:
            return "sentinel_power"
        if sample.wind_speed_mps < self.policy.min_wind_mps or sample.wind_speed_mps > self.policy.max_wind_mps:
            return "wind_out_of_range"
        if sample.turbulence_intensity < 0.0:
            return "negative_turbulence"
        if abs(sample.yaw_error_deg) > self.policy.max_yaw_abs_deg:
            return "yaw_sensor_fault"
        if sample.slot_weight <= 0.0:
            return "zero_slot_weight"
        return "active"

    def mask_sample(self, sample: ScadaSlotSample) -> MaskedSlotRecord:
        """Convert a raw SCADA slot into a zero-contribution masked record when invalid."""
        reason = self._classify_mask_reason(sample)
        if reason != "active":
            return MaskedSlotRecord(
                turbine_id=sample.turbine_id,
                shard_id=sample.shard_id,
                slot_index=sample.slot_index,
                timestamp_ms=sample.timestamp_ms,
                wind_speed_mps=0.0,
                active_power_kw=0.0,
                turbulence_intensity=0.0,
                yaw_error_deg=0.0,
                effective_weight=0.0,
                is_masked=True,
                mask_reason=reason,
                calib_version=sample.calib_version,
            )
        return MaskedSlotRecord(
            turbine_id=sample.turbine_id,
            shard_id=sample.shard_id,
            slot_index=sample.slot_index,
            timestamp_ms=sample.timestamp_ms,
            wind_speed_mps=float(sample.wind_speed_mps),
            active_power_kw=float(sample.active_power_kw),
            turbulence_intensity=float(sample.turbulence_intensity),
            yaw_error_deg=float(sample.yaw_error_deg),
            effective_weight=float(sample.slot_weight),
            is_masked=False,
            mask_reason="active",
            calib_version=sample.calib_version,
        )

    def gate_causal_window(
        self,
        samples: Iterable[ScadaSlotSample],
        cutoff_ts_ms: int | None = None,
    ) -> Tuple[List[MaskedSlotRecord], IntakeWindowReport]:
        """Filter out future-timestamp lookahead samples and apply deterministic masking."""
        effective_cutoff = cutoff_ts_ms if cutoff_ts_ms is not None else self.policy.cutoff_ts_ms
        min_allowed_ts = None
        if effective_cutoff is not None and self.policy.window_span_ms is not None:
            min_allowed_ts = effective_cutoff - self.policy.window_span_ms

        total = 0
        accepted_active = 0
        masked_slots = 0
        future_gated = 0
        stale_window_gated = 0
        reasons: dict[str, int] = {}
        accepted_records: List[MaskedSlotRecord] = []

        for sample in samples:
            total += 1
            if not sample.turbine_id or not sample.shard_id:
                raise IntakeValidationError("turbine_id and shard_id must be non-empty")
            if sample.slot_index < 0:
                raise IntakeValidationError("slot_index must be non-negative")
            if effective_cutoff is not None and sample.timestamp_ms > effective_cutoff:
                if self.policy.strict_future_reject:
                    raise IntakeValidationError(
                        f"future timestamp {sample.timestamp_ms} exceeds cutoff {effective_cutoff}"
                    )
                future_gated += 1
                reasons["future_gated"] = reasons.get("future_gated", 0) + 1
                continue
            if min_allowed_ts is not None and sample.timestamp_ms < min_allowed_ts:
                stale_window_gated += 1
                reasons["stale_window_gated"] = reasons.get("stale_window_gated", 0) + 1
                continue

            record = self.mask_sample(sample)
            reasons[record.mask_reason] = reasons.get(record.mask_reason, 0) + 1
            if record.is_masked:
                masked_slots += 1
            else:
                accepted_active += 1
            accepted_records.append(record)

        accepted_records.sort(key=lambda r: r.canonical_key())
        report = IntakeWindowReport(
            farm_id=self.policy.farm_id,
            calib_version=self.policy.calib_version,
            total_received=total,
            accepted_active=accepted_active,
            masked_slots=masked_slots,
            future_gated=future_gated,
            stale_window_gated=stale_window_gated,
            reasons=reasons,
        )
        return accepted_records, report

    def build_micro_batches(
        self,
        records: Sequence[MaskedSlotRecord],
        micro_batch_size: int | None = None,
        cutoff_ts_ms: int | None = None,
    ) -> List[MicroBatchSlice]:
        """Slice canonically ordered records into fixed-width micro-batches."""
        batch_size = micro_batch_size or self.policy.micro_batch_size
        if batch_size <= 0:
            raise IntakeValidationError("micro_batch_size must be positive")
        ordered = sorted(records, key=lambda r: r.canonical_key())
        slices: List[MicroBatchSlice] = []
        for idx in range(0, len(ordered), batch_size):
            chunk = tuple(ordered[idx : idx + batch_size])
            active_count = sum(1 for item in chunk if not item.is_masked)
            masked_count = len(chunk) - active_count
            total_weight = sum(item.effective_weight for item in chunk if not item.is_masked)
            slices.append(
                MicroBatchSlice(
                    batch_index=len(slices),
                    farm_id=self.policy.farm_id,
                    calib_version=self.policy.calib_version,
                    cutoff_ts_ms=cutoff_ts_ms,
                    records=chunk,
                    active_count=active_count,
                    masked_count=masked_count,
                    total_weight=total_weight,
                )
            )
        return slices

    def ingest_and_slice(
        self,
        samples: Iterable[ScadaSlotSample],
        micro_batch_size: int | None = None,
        cutoff_ts_ms: int | None = None,
    ) -> Tuple[List[MicroBatchSlice], IntakeWindowReport]:
        """Gate causal window, apply slot masking, and return deterministic micro-batches."""
        records, report = self.gate_causal_window(samples, cutoff_ts_ms=cutoff_ts_ms)
        slices = self.build_micro_batches(
            records,
            micro_batch_size=micro_batch_size,
            cutoff_ts_ms=cutoff_ts_ms,
        )
        return slices, report

    def partition_by_shard(
        self,
        records: Sequence[MaskedSlotRecord],
    ) -> dict[str, Tuple[MaskedSlotRecord, ...]]:
        """Group canonically sorted records by shard_id for distributed reduction."""
        buckets: dict[str, List[MaskedSlotRecord]] = {}
        for rec in sorted(records, key=lambda r: r.canonical_key()):
            buckets.setdefault(rec.shard_id, []).append(rec)
        return {shard_id: tuple(items) for shard_id, items in sorted(buckets.items())}
