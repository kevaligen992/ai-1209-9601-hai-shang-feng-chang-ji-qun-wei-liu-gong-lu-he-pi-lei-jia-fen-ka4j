"""Micro-batch gradient accumulation, L2 norm clipping, and epoch-isolated updates."""

from __future__ import annotations

import math
from typing import Iterable, Sequence, Tuple

from offshore_wake_reduce.turbine_shard_sum.contracts import (
    CompensatedScalar,
    ShardReductionVector,
)

from .contracts import (
    YawAccumConfig,
    YawAccumError,
    YawGradientBuffer,
    YawParamState,
    YawStepReceipt,
)


class YawAccumService:
    """Accumulates shard-reduced aerodynamic signals into deterministic parameter steps."""

    def __init__(self, config: YawAccumConfig | None = None) -> None:
        self.config = config or YawAccumConfig()
        self.config.validate()

    def sync_calibration(self, calib_version: str, epoch_id: int) -> None:
        updated = YawAccumConfig(
            calib_version=calib_version,
            learning_rate=self.config.learning_rate,
            grad_clip_norm=self.config.grad_clip_norm,
            yaw_decay=self.config.yaw_decay,
            momentum=self.config.momentum,
            epoch_id=epoch_id,
        )
        updated.validate()
        self.config = updated

    def empty_buffer(self) -> YawGradientBuffer:
        zero = CompensatedScalar(0.0, 0.0)
        return YawGradientBuffer(
            calib_version=self.config.calib_version,
            epoch_id=self.config.epoch_id,
            active_count=0,
            weight_sum=zero,
            grad_power=zero,
            grad_wind=zero,
            grad_turbulence=zero,
            grad_yaw=zero,
        )

    def _validate_state_and_vec(
        self,
        state: YawParamState,
        vec: ShardReductionVector,
    ) -> None:
        if state.calib_version != self.config.calib_version:
            raise YawAccumError(
                f"state calibration {state.calib_version} != active {self.config.calib_version}"
            )
        if state.epoch_id != self.config.epoch_id:
            raise YawAccumError(
                f"state epoch {state.epoch_id} != active {self.config.epoch_id}"
            )
        if vec.calib_version != self.config.calib_version:
            raise YawAccumError(
                f"shard vector calibration {vec.calib_version} != active {self.config.calib_version}"
            )

    def accumulate_shard_vector(
        self,
        buffer: YawGradientBuffer,
        vec: ShardReductionVector,
        state: YawParamState,
        shard_scale: float = 1.0,
    ) -> YawGradientBuffer:
        """Accumulate one reduced shard vector into the compensated gradient buffer."""
        if buffer.calib_version != self.config.calib_version or buffer.epoch_id != self.config.epoch_id:
            raise YawAccumError("gradient buffer belongs to a stale calibration or epoch")
        self._validate_state_and_vec(state, vec)
        if shard_scale < 0.0 or not math.isfinite(shard_scale):
            raise YawAccumError("shard_scale must be non-negative and finite")

        w_val = vec.weight_sum.value
        if vec.active_count == 0 or w_val <= 0.0 or shard_scale == 0.0:
            return buffer

        # Compute surrogate gradient contribution proportional to the shard's compensated sums.
        w0, w1, w2, w3 = state.weights
        scaled_w = CompensatedScalar(
            hi=vec.weight_sum.hi * shard_scale,
            lo=vec.weight_sum.lo * shard_scale,
        )
        p_sum = vec.norm_power_sum.value
        v_sum = vec.norm_wind_sum.value
        ti_sum = vec.turbulence_flux_sum.value
        yaw_sum = vec.yaw_torque_sum.value

        # Surrogate error residual anchored on fixed state weights so micro-batches stay linear & additive.
        residual_p = (w0 * p_sum + w1 * v_sum) - 0.5 * p_sum
        residual_v = (w1 * v_sum + w2 * ti_sum) - 0.35 * v_sum
        residual_ti = (w2 * ti_sum + w3 * yaw_sum) + 0.15 * ti_sum
        residual_yaw = (w3 * yaw_sum + w0 * p_sum * 0.1) + 0.25 * yaw_sum

        return YawGradientBuffer(
            calib_version=buffer.calib_version,
            epoch_id=buffer.epoch_id,
            active_count=buffer.active_count + vec.active_count,
            weight_sum=buffer.weight_sum.merge(scaled_w),
            grad_power=buffer.grad_power.add(residual_p * shard_scale),
            grad_wind=buffer.grad_wind.add(residual_v * shard_scale),
            grad_turbulence=buffer.grad_turbulence.add(residual_ti * shard_scale),
            grad_yaw=buffer.grad_yaw.add(residual_yaw * shard_scale),
        )

    def merge_buffers(self, buffers: Sequence[YawGradientBuffer]) -> YawGradientBuffer:
        """Merge micro-batch gradient buffers deterministically."""
        if not buffers:
            return self.empty_buffer()
        acc = self.empty_buffer()
        for buf in buffers:
            if buf.calib_version != self.config.calib_version or buf.epoch_id != self.config.epoch_id:
                raise YawAccumError("cannot merge buffer from mismatched calibration or epoch")
            acc = YawGradientBuffer(
                calib_version=acc.calib_version,
                epoch_id=acc.epoch_id,
                active_count=acc.active_count + buf.active_count,
                weight_sum=acc.weight_sum.merge(buf.weight_sum),
                grad_power=acc.grad_power.merge(buf.grad_power),
                grad_wind=acc.grad_wind.merge(buf.grad_wind),
                grad_turbulence=acc.grad_turbulence.merge(buf.grad_turbulence),
                grad_yaw=acc.grad_yaw.merge(buf.grad_yaw),
            )
        return acc

    def accumulate_many(
        self,
        vectors: Iterable[ShardReductionVector],
        state: YawParamState,
        shard_scales: dict[str, float] | None = None,
    ) -> YawGradientBuffer:
        """Accumulate a collection of shard vectors sorted canonically by shard_id."""
        buf = self.empty_buffer()
        for vec in sorted(vectors, key=lambda v: v.shard_id):
            scale = shard_scales.get(vec.shard_id, 1.0) if shard_scales else 1.0
            buf = self.accumulate_shard_vector(buf, vec, state, shard_scale=scale)
        return buf

    def apply_step(
        self,
        state: YawParamState,
        buffer: YawGradientBuffer,
    ) -> Tuple[YawParamState, YawStepReceipt]:
        """Apply decay, L2 gradient clipping, and momentum update from accumulated buffer."""
        if state.calib_version != self.config.calib_version or state.epoch_id != self.config.epoch_id:
            raise YawAccumError("parameter state does not match active calibration/epoch")
        if buffer.calib_version != self.config.calib_version or buffer.epoch_id != self.config.epoch_id:
            raise YawAccumError("gradient buffer does not match active calibration/epoch")

        total_weight = buffer.weight_sum.value
        if buffer.active_count == 0 or total_weight <= 0.0:
            receipt = YawStepReceipt(
                calib_version=state.calib_version,
                epoch_id=state.epoch_id,
                prev_step=state.step_count,
                next_step=state.step_count,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                was_clipped=False,
                skipped_empty=True,
                applied_weight=0.0,
                updated_weights=state.weights,
            )
            return state, receipt

        g_mean = buffer.mean_gradient_tuple()
        decayed = tuple(g + self.config.yaw_decay * w for g, w in zip(g_mean, state.weights))
        raw_norm = math.sqrt(sum(val * val for val in decayed))

        was_clipped = raw_norm > self.config.grad_clip_norm
        if was_clipped and raw_norm > 0.0:
            clip_factor = self.config.grad_clip_norm / raw_norm
            clipped = tuple(val * clip_factor for val in decayed)
            clipped_norm = self.config.grad_clip_norm
        else:
            clipped = decayed
            clipped_norm = raw_norm

        new_vel = tuple(
            self.config.momentum * v + g for v, g in zip(state.velocity, clipped)
        )
        new_weights = tuple(
            w - self.config.learning_rate * v for w, v in zip(state.weights, new_vel)
        )

        next_state = YawParamState(
            calib_version=state.calib_version,
            epoch_id=state.epoch_id,
            step_count=state.step_count + 1,
            weights=(new_weights[0], new_weights[1], new_weights[2], new_weights[3]),
            velocity=(new_vel[0], new_vel[1], new_vel[2], new_vel[3]),
        )
        receipt = YawStepReceipt(
            calib_version=state.calib_version,
            epoch_id=state.epoch_id,
            prev_step=state.step_count,
            next_step=next_state.step_count,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            skipped_empty=False,
            applied_weight=total_weight,
            updated_weights=next_state.weights,
        )
        return next_state, receipt

    def isolate_rollback_state(
        self,
        restored_weights: Tuple[float, float, float, float],
        restored_step_count: int,
        calib_version: str,
        new_epoch_id: int,
    ) -> Tuple[YawParamState, YawGradientBuffer]:
        """Reset velocity and pending gradient buffer upon calibration version rollback."""
        self.sync_calibration(calib_version=calib_version, epoch_id=new_epoch_id)
        clean_state = YawParamState(
            calib_version=calib_version,
            epoch_id=new_epoch_id,
            step_count=restored_step_count,
            weights=restored_weights,
            velocity=(0.0, 0.0, 0.0, 0.0),
        )
        return clean_state, self.empty_buffer()
