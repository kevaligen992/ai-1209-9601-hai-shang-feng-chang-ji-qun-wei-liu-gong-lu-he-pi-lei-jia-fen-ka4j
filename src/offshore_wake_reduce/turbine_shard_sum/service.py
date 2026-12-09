"""Order-invariant compensated summation and multi-turbine shard tree reduction."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence, Tuple

from offshore_wake_reduce.wake_mask_norm.contracts import NormalizedWakeFrame, NormalizedWakeSlot

from .contracts import (
    CompensatedScalar,
    ShardReduceError,
    ShardReductionVector,
    TurbineSlotAggregate,
)


class TurbineShardReducer:
    """Performs streaming compensated reduction across shards and turbine slots."""

    def __init__(self, calib_version: str = "cal-v1.0.0", chunk_size: int = 32) -> None:
        if not calib_version.strip():
            raise ShardReduceError("calib_version must be non-empty")
        if chunk_size <= 0:
            raise ShardReduceError("chunk_size must be positive")
        self.calib_version = calib_version
        self.chunk_size = chunk_size

    def set_calib_version(self, calib_version: str) -> None:
        if not calib_version.strip():
            raise ShardReduceError("calib_version must be non-empty")
        self.calib_version = calib_version

    def empty_vector(self, shard_id: str = "merged") -> ShardReductionVector:
        zero = CompensatedScalar(0.0, 0.0)
        return ShardReductionVector(
            shard_id=shard_id,
            calib_version=self.calib_version,
            active_count=0,
            masked_count=0,
            weight_sum=zero,
            norm_power_sum=zero,
            norm_wind_sum=zero,
            turbulence_flux_sum=zero,
            yaw_torque_sum=zero,
            turbine_keys=(),
        )

    def _slot_contributions(self, slot: NormalizedWakeSlot) -> Tuple[float, float, float, float, float]:
        """Extract strictly zeroed contributions for masked slots."""
        if slot.is_masked or slot.effective_weight <= 0.0:
            return (0.0, 0.0, 0.0, 0.0, 0.0)
        w = slot.effective_weight
        if not (
            math.isfinite(w)
            and math.isfinite(slot.norm_power)
            and math.isfinite(slot.norm_wind)
            and math.isfinite(slot.turbulence_intensity)
            and math.isfinite(slot.yaw_error_deg)
        ):
            raise ShardReduceError(f"non-finite slot feature encountered on {slot.turbine_id}")
        p_term = w * slot.norm_power
        v_term = w * slot.norm_wind
        ti_term = w * slot.turbulence_intensity * (1.0 + abs(slot.norm_wind))
        yaw_term = w * math.sin(math.radians(slot.yaw_error_deg)) * (1.0 + slot.turbulence_intensity)
        return (w, p_term, v_term, ti_term, yaw_term)

    def reduce_slots_streaming(
        self,
        slots: Iterable[NormalizedWakeSlot],
        shard_id: str = "stream",
        sort_chunk: bool = True,
    ) -> ShardReductionVector:
        """Reduce normalized slots using bounded chunk buffers and compensated accumulation."""
        w_acc = CompensatedScalar()
        p_acc = CompensatedScalar()
        v_acc = CompensatedScalar()
        ti_acc = CompensatedScalar()
        yaw_acc = CompensatedScalar()
        active_count = 0
        masked_count = 0
        turbines: set[str] = set()

        def consume_batch(batch: List[NormalizedWakeSlot]) -> None:
            nonlocal w_acc, p_acc, v_acc, ti_acc, yaw_acc, active_count, masked_count
            ordered = sorted(batch, key=lambda s: s.canonical_key()) if sort_chunk else batch
            for slot in ordered:
                if slot.calib_version != self.calib_version:
                    raise ShardReduceError(
                        f"slot calibration mismatch: {slot.calib_version} != {self.calib_version}"
                    )
                if slot.is_masked or slot.effective_weight <= 0.0:
                    masked_count += 1
                    continue
                w, p_term, v_term, ti_term, yaw_term = self._slot_contributions(slot)
                w_acc = w_acc.add(w)
                p_acc = p_acc.add(p_term)
                v_acc = v_acc.add(v_term)
                ti_acc = ti_acc.add(ti_term)
                yaw_acc = yaw_acc.add(yaw_term)
                active_count += 1
                turbines.add(slot.turbine_id)

        buffer: List[NormalizedWakeSlot] = []
        for slot in slots:
            buffer.append(slot)
            if len(buffer) >= self.chunk_size:
                consume_batch(buffer)
                buffer.clear()
        if buffer:
            consume_batch(buffer)
            buffer.clear()

        return ShardReductionVector(
            shard_id=shard_id,
            calib_version=self.calib_version,
            active_count=active_count,
            masked_count=masked_count,
            weight_sum=w_acc,
            norm_power_sum=p_acc,
            norm_wind_sum=v_acc,
            turbulence_flux_sum=ti_acc,
            yaw_torque_sum=yaw_acc,
            turbine_keys=tuple(sorted(turbines)),
        )

    def reduce_frame(
        self,
        frame: NormalizedWakeFrame,
        shard_id: str | None = None,
    ) -> ShardReductionVector:
        """Reduce a NormalizedWakeFrame into a compensated ShardReductionVector."""
        if frame.calib_version != self.calib_version:
            raise ShardReduceError(
                f"frame calibration mismatch: {frame.calib_version} != {self.calib_version}"
            )
        return self.reduce_slots_streaming(
            frame.slots,
            shard_id=shard_id or frame.frame_id,
            sort_chunk=True,
        )

    def merge_shard_vectors(
        self,
        vectors: Sequence[ShardReductionVector],
        merged_shard_id: str = "merged",
    ) -> ShardReductionVector:
        """Deterministically merge shard vectors sorted by shard_id."""
        if not vectors:
            return self.empty_vector(merged_shard_id)

        ordered = sorted(vectors, key=lambda v: v.shard_id)
        target_ver = ordered[0].calib_version
        w_acc = CompensatedScalar()
        p_acc = CompensatedScalar()
        v_acc = CompensatedScalar()
        ti_acc = CompensatedScalar()
        yaw_acc = CompensatedScalar()
        active_count = 0
        masked_count = 0
        turbines: set[str] = set()

        for vec in ordered:
            if vec.calib_version != target_ver:
                raise ShardReduceError(
                    f"cannot merge shards across calibration versions: {vec.calib_version} vs {target_ver}"
                )
            w_acc = w_acc.merge(vec.weight_sum)
            p_acc = p_acc.merge(vec.norm_power_sum)
            v_acc = v_acc.merge(vec.norm_wind_sum)
            ti_acc = ti_acc.merge(vec.turbulence_flux_sum)
            yaw_acc = yaw_acc.merge(vec.yaw_torque_sum)
            active_count += vec.active_count
            masked_count += vec.masked_count
            turbines.update(vec.turbine_keys)

        return ShardReductionVector(
            shard_id=merged_shard_id,
            calib_version=target_ver,
            active_count=active_count,
            masked_count=masked_count,
            weight_sum=w_acc,
            norm_power_sum=p_acc,
            norm_wind_sum=v_acc,
            turbulence_flux_sum=ti_acc,
            yaw_torque_sum=yaw_acc,
            turbine_keys=tuple(sorted(turbines)),
        )

    def subtract_shard_vector(
        self,
        total: ShardReductionVector,
        retracted: ShardReductionVector,
    ) -> ShardReductionVector:
        """Retract a previously merged shard contribution cleanly."""
        if total.calib_version != retracted.calib_version:
            raise ShardReduceError("calibration mismatch during shard retraction")
        return ShardReductionVector(
            shard_id=total.shard_id,
            calib_version=total.calib_version,
            active_count=max(0, total.active_count - retracted.active_count),
            masked_count=max(0, total.masked_count - retracted.masked_count),
            weight_sum=total.weight_sum.subtract(retracted.weight_sum),
            norm_power_sum=total.norm_power_sum.subtract(retracted.norm_power_sum),
            norm_wind_sum=total.norm_wind_sum.subtract(retracted.norm_wind_sum),
            turbulence_flux_sum=total.turbulence_flux_sum.subtract(retracted.turbulence_flux_sum),
            yaw_torque_sum=total.yaw_torque_sum.subtract(retracted.yaw_torque_sum),
            turbine_keys=total.turbine_keys,
        )

    def aggregate_by_turbine(
        self,
        slots: Iterable[NormalizedWakeSlot],
    ) -> Dict[str, TurbineSlotAggregate]:
        """Compute O(K) per-turbine streaming summaries without retaining slot history."""
        accum: Dict[str, Tuple[int, CompensatedScalar, CompensatedScalar, CompensatedScalar]] = {}
        for slot in slots:
            if slot.is_masked or slot.effective_weight <= 0.0:
                continue
            w = slot.effective_weight
            cnt, w_s, p_s, y_s = accum.get(
                slot.turbine_id,
                (0, CompensatedScalar(), CompensatedScalar(), CompensatedScalar()),
            )
            accum[slot.turbine_id] = (
                cnt + 1,
                w_s.add(w),
                p_s.add(w * slot.norm_power),
                y_s.add(w * slot.yaw_error_deg),
            )
        return {
            tid: TurbineSlotAggregate(
                turbine_id=tid,
                active_count=cnt,
                weight_sum=w_s,
                power_sum=p_s,
                yaw_sum=y_s,
            )
            for tid, (cnt, w_s, p_s, y_s) in sorted(accum.items())
        }
