"""Unit tests for yaw gradient accumulation, clipping, decay, and epoch isolation."""

from __future__ import annotations

import unittest

from offshore_wake_reduce.turbine_shard_sum import (
    CompensatedScalar,
    ShardReductionVector,
)
from offshore_wake_reduce.yaw_accum_step import (
    YawAccumConfig,
    YawAccumError,
    YawAccumService,
    YawParamState,
)


def _vec(
    shard_id: str,
    p: float,
    v: float = 0.4,
    ti: float = 0.2,
    yaw: float = 0.1,
    w: float = 2.0,
    cnt: int = 2,
    calib: str = "cal-v1.0.0",
) -> ShardReductionVector:
    return ShardReductionVector(
        shard_id=shard_id,
        calib_version=calib,
        active_count=cnt,
        masked_count=0,
        weight_sum=CompensatedScalar(w, 0.0),
        norm_power_sum=CompensatedScalar(p, 0.0),
        norm_wind_sum=CompensatedScalar(v, 0.0),
        turbulence_flux_sum=CompensatedScalar(ti, 0.0),
        yaw_torque_sum=CompensatedScalar(yaw, 0.0),
        turbine_keys=("WTG-01",),
    )


class TestYawAccumStep(unittest.TestCase):
    def test_micro_batch_accumulation_matches_merged_vector(self) -> None:
        svc = YawAccumService(YawAccumConfig(learning_rate=0.05, momentum=0.2))
        state = YawParamState(calib_version="cal-v1.0.0", epoch_id=1, step_count=0)
        v1 = _vec("s1", 1.2, 0.3, 0.15, 0.2, w=2.0, cnt=2)
        v2 = _vec("s2", -0.4, 0.7, 0.25, -0.1, w=3.0, cnt=3)

        buf_micro = svc.accumulate_many([v1, v2], state)
        next_micro, _ = svc.apply_step(state, buf_micro)

        merged = _vec("merged", 0.8, 1.0, 0.40, 0.1, w=5.0, cnt=5)
        buf_full = svc.accumulate_many([merged], state)
        next_full, _ = svc.apply_step(state, buf_full)

        for a, b in zip(next_micro.weights, next_full.weights):
            self.assertAlmostEqual(a, b, places=12)

    def test_empty_buffer_is_noop_step(self) -> None:
        svc = YawAccumService()
        state = YawParamState(calib_version="cal-v1.0.0", epoch_id=1, step_count=3)
        next_state, receipt = svc.apply_step(state, svc.empty_buffer())
        self.assertTrue(receipt.skipped_empty)
        self.assertEqual(next_state, state)

    def test_gradient_clipping_bounds_step_norm(self) -> None:
        svc = YawAccumService(YawAccumConfig(grad_clip_norm=0.5, learning_rate=0.1, yaw_decay=0.0))
        state = YawParamState(calib_version="cal-v1.0.0", epoch_id=1, step_count=0)
        extreme = _vec("extreme", p=500.0, v=400.0, ti=300.0, yaw=200.0, w=1.0, cnt=1)
        buf = svc.accumulate_many([extreme], state)
        _, receipt = svc.apply_step(state, buf)
        self.assertTrue(receipt.was_clipped)
        self.assertAlmostEqual(receipt.clipped_grad_norm, 0.5, places=12)

    def test_stale_epoch_or_calibration_rejected(self) -> None:
        svc = YawAccumService(YawAccumConfig(calib_version="cal-v2.0.0", epoch_id=2))
        stale_state = YawParamState(calib_version="cal-v1.0.0", epoch_id=1, step_count=0)
        with self.assertRaises(YawAccumError):
            svc.accumulate_many([_vec("s1", 1.0, calib="cal-v2.0.0")], stale_state)

    def test_isolate_rollback_clears_velocity_and_syncs_epoch(self) -> None:
        svc = YawAccumService(YawAccumConfig(calib_version="cal-v2.0.0", epoch_id=2))
        clean_state, clean_buf = svc.isolate_rollback_state(
            restored_weights=(0.4, 0.2, -0.1, -0.2),
            restored_step_count=5,
            calib_version="cal-v1.0.0",
            new_epoch_id=3,
        )
        self.assertEqual(clean_state.velocity, (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(clean_state.epoch_id, 3)
        self.assertEqual(clean_buf.active_count, 0)

    def test_invalid_config_rejected(self) -> None:
        with self.assertRaises(YawAccumError):
            YawAccumService(YawAccumConfig(momentum=1.0))
