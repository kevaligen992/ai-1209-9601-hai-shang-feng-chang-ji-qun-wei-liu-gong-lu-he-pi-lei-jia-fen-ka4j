"""Unit tests for deterministic shard reduction and compensated summation."""

from __future__ import annotations

import random
import unittest

from offshore_wake_reduce.turbine_shard_sum import (
    CompensatedScalar,
    ShardReduceError,
    TurbineShardReducer,
)
from offshore_wake_reduce.wake_mask_norm import NormalizedWakeSlot


def _slot(
    idx: int,
    norm_power: float,
    norm_wind: float = 0.25,
    ti: float = 0.12,
    yaw: float = 3.0,
    weight: float = 1.0,
    masked: bool = False,
    shard_id: str = "shard-a",
    calib: str = "cal-v1.0.0",
) -> NormalizedWakeSlot:
    return NormalizedWakeSlot(
        turbine_id=f"WTG-{(idx % 4) + 1:02d}",
        shard_id=shard_id,
        slot_index=idx,
        timestamp_ms=1_700_000_000_000 + idx * 500,
        norm_power=0.0 if masked else norm_power,
        norm_wind=0.0 if masked else norm_wind,
        wake_confidence=0.0 if masked else 0.1,
        turbulence_intensity=0.0 if masked else ti,
        yaw_error_deg=0.0 if masked else yaw,
        effective_weight=0.0 if masked else weight,
        is_masked=masked,
        calib_version=calib,
    )


class TestTurbineShardSum(unittest.TestCase):
    def test_compensated_scalar_preserves_small_increments_on_huge_base(self) -> None:
        acc = CompensatedScalar(1.0e16, 0.0)
        for _ in range(1000):
            acc = acc.add(0.125)
        acc = acc.subtract(CompensatedScalar(1.0e16, 0.0))
        self.assertAlmostEqual(acc.value, 125.0, places=9)

    def test_order_and_shard_partition_equivalence(self) -> None:
        reducer = TurbineShardReducer(chunk_size=128)
        slots = [_slot(i, norm_power=((i % 5) - 2) * 0.4 + 1e-6 * i, shard_id=f"s-{i % 3}") for i in range(18)]
        full = reducer.reduce_slots_streaming(slots, shard_id="full")

        shuffled = list(slots)
        random.Random(99).shuffle(shuffled)
        shuf_vec = reducer.reduce_slots_streaming(shuffled, shard_id="shuffled")
        self.assertAlmostEqual(full.norm_power_sum.value, shuf_vec.norm_power_sum.value, places=12)
        self.assertAlmostEqual(full.yaw_torque_sum.value, shuf_vec.yaw_torque_sum.value, places=12)

        part_vecs = [
            reducer.reduce_slots_streaming([s for s in slots if s.shard_id == f"s-{k}"], shard_id=f"s-{k}")
            for k in range(3)
        ]
        merged = reducer.merge_shard_vectors(part_vecs)
        self.assertAlmostEqual(merged.norm_power_sum.value, full.norm_power_sum.value, places=12)
        self.assertAlmostEqual(merged.weight_sum.value, full.weight_sum.value, places=12)

    def test_masked_slots_have_zero_contribution(self) -> None:
        reducer = TurbineShardReducer()
        base = [_slot(i, norm_power=0.6) for i in range(4)]
        with_masked = base + [_slot(99, norm_power=999.0, masked=True)]
        r_base = reducer.reduce_slots_streaming(base)
        r_mask = reducer.reduce_slots_streaming(with_masked)
        self.assertEqual(r_base.as_float_tuple(), r_mask.as_float_tuple())
        self.assertEqual(r_mask.masked_count, 1)

    def test_subtract_shard_vector_reverses_contribution(self) -> None:
        reducer = TurbineShardReducer()
        s_a = reducer.reduce_slots_streaming([_slot(i, 0.5, shard_id="a") for i in range(3)], shard_id="a")
        s_b = reducer.reduce_slots_streaming([_slot(i + 3, -0.3, shard_id="b") for i in range(3)], shard_id="b")
        merged = reducer.merge_shard_vectors([s_a, s_b])
        reverted = reducer.subtract_shard_vector(merged, s_b)
        for x, y in zip(reverted.as_float_tuple(), s_a.as_float_tuple()):
            self.assertAlmostEqual(x, y, places=12)

    def test_aggregate_by_turbine_computes_per_unit_means(self) -> None:
        reducer = TurbineShardReducer()
        slots = [
            _slot(0, norm_power=1.0, yaw=4.0),
            _slot(4, norm_power=3.0, yaw=8.0),
            _slot(1, norm_power=2.0, yaw=-2.0),
            _slot(2, norm_power=99.0, masked=True),
        ]
        aggs = reducer.aggregate_by_turbine(slots)
        self.assertEqual(list(aggs.keys()), ["WTG-01", "WTG-02"])
        self.assertAlmostEqual(aggs["WTG-01"].mean_norm_power, 2.0, places=12)
        self.assertAlmostEqual(aggs["WTG-01"].mean_yaw_error, 6.0, places=12)

    def test_mismatched_calibration_raises(self) -> None:
        reducer = TurbineShardReducer(calib_version="cal-v1.0.0")
        bad_slot = _slot(0, 0.5, calib="cal-v2.0.0")
        with self.assertRaises(ShardReduceError):
            reducer.reduce_slots_streaming([bad_slot])
