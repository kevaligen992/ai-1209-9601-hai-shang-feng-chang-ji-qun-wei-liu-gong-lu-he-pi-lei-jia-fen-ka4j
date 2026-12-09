"""Unit tests for masked wake normalization, offset variance stability, and bounds."""

from __future__ import annotations

import math
import unittest

from offshore_wake_reduce.nacelle_intake import MaskedSlotRecord
from offshore_wake_reduce.wake_mask_norm import (
    WakeMaskNormalizer,
    WakeNormError,
    WakeScaleConfig,
)


def _rec(
    idx: int,
    power: float,
    wind: float = 10.0,
    ti: float = 0.12,
    weight: float = 1.0,
    masked: bool = False,
    calib: str = "cal-v1.0.0",
) -> MaskedSlotRecord:
    return MaskedSlotRecord(
        turbine_id=f"WTG-{idx:02d}",
        shard_id="shard-01",
        slot_index=idx,
        timestamp_ms=1_700_000_000_000 + idx * 1000,
        wind_speed_mps=0.0 if masked else wind,
        active_power_kw=0.0 if masked else power,
        turbulence_intensity=0.0 if masked else ti,
        yaw_error_deg=0.0 if masked else 1.5,
        effective_weight=0.0 if masked else weight,
        is_masked=masked,
        mask_reason="padding" if masked else "active",
        calib_version=calib,
    )


class TestWakeMaskNorm(unittest.TestCase):
    def test_large_offset_variance_stability(self) -> None:
        norm = WakeMaskNormalizer(WakeScaleConfig(min_variance_floor=1e-18))
        offset = 1.0e11
        records = [
            _rec(0, offset + 1.0, wind=10.0),
            _rec(1, offset + 2.0, wind=11.0),
            _rec(2, offset + 3.0, wind=12.0),
        ]
        stats = norm.resolve_stats(norm.accumulate_bucket(records))
        self.assertFalse(stats.zero_variance_fallback)
        self.assertAlmostEqual(stats.mean_power_kw - offset, 2.0, places=9)
        self.assertAlmostEqual(stats.var_power_kw, 2.0 / 3.0, places=9)

    def test_zero_variance_and_empty_bucket_guard(self) -> None:
        norm = WakeMaskNormalizer()
        const_records = [_rec(i, 2200.0, wind=11.5) for i in range(4)]
        const_frame = norm.normalize_frame(const_records, frame_id="const")
        self.assertTrue(const_frame.stats.zero_variance_fallback)
        self.assertFalse(const_frame.stats.empty_bucket)
        for slot in const_frame.slots:
            self.assertEqual(slot.norm_power, 0.0)
            self.assertEqual(slot.norm_wind, 0.0)

        masked_only = [_rec(i, 2200.0, masked=True) for i in range(3)]
        empty_frame = norm.normalize_frame(masked_only, frame_id="empty")
        self.assertTrue(empty_frame.stats.empty_bucket)
        self.assertEqual(empty_frame.confidence_sum, 0.0)
        for slot in empty_frame.slots:
            self.assertEqual(slot.wake_confidence, 0.0)

    def test_bucket_merge_matches_full_accumulation(self) -> None:
        norm = WakeMaskNormalizer()
        records = [_rec(i, 1500.0 + i * 175.0, wind=8.0 + i * 0.6) for i in range(7)]
        full_stats = norm.resolve_stats(norm.accumulate_bucket(records))
        b1 = norm.accumulate_bucket(records[:2])
        b2 = norm.accumulate_bucket(records[2:5])
        b3 = norm.accumulate_bucket(records[5:])
        merged_stats = norm.resolve_stats(norm.merge_buckets([b1, b2, b3]))
        self.assertAlmostEqual(merged_stats.mean_power_kw, full_stats.mean_power_kw, places=11)
        self.assertAlmostEqual(merged_stats.var_power_kw, full_stats.var_power_kw, places=11)
        self.assertAlmostEqual(merged_stats.mean_wind_mps, full_stats.mean_wind_mps, places=11)

    def test_masked_slots_receive_zero_confidence_and_zero_moments(self) -> None:
        norm = WakeMaskNormalizer()
        base = [_rec(0, 1000.0, wind=8.0), _rec(1, 2000.0, wind=12.0)]
        with_pad = base + [_rec(2, 999999.0, wind=50.0, masked=True)]
        f_base = norm.normalize_frame(base)
        f_pad = norm.normalize_frame(with_pad)
        self.assertAlmostEqual(f_base.stats.mean_power_kw, f_pad.stats.mean_power_kw, places=12)
        self.assertAlmostEqual(f_base.stats.var_power_kw, f_pad.stats.var_power_kw, places=12)
        self.assertEqual(f_pad.slots[-1].wake_confidence, 0.0)
        self.assertEqual(f_pad.slots[-1].norm_power, 0.0)

    def test_extreme_turbulence_confidence_no_overflow_or_underflow(self) -> None:
        norm = WakeMaskNormalizer(WakeScaleConfig(turbulence_gain=1000.0, softmax_temp=0.5))
        high_ti = [_rec(0, 1500.0, ti=2.5), _rec(1, 1700.0, ti=2.8)]
        frame_hi = norm.normalize_frame(high_ti)
        self.assertAlmostEqual(frame_hi.confidence_sum, 1.0, places=12)
        for slot in frame_hi.slots:
            self.assertTrue(math.isfinite(slot.wake_confidence))

        low_ti = [_rec(0, 1500.0, ti=0.0), _rec(1, 1700.0, ti=0.001)]
        norm_neg = WakeMaskNormalizer(WakeScaleConfig(turbulence_gain=5000.0, softmax_temp=1.0))
        frame_lo = norm_neg.normalize_frame(low_ti)
        self.assertAlmostEqual(frame_lo.confidence_sum, 1.0, places=12)

    def test_merge_rejects_mismatched_calibration_buckets(self) -> None:
        norm_a = WakeMaskNormalizer(WakeScaleConfig(calib_version="cal-v1"))
        norm_b = WakeMaskNormalizer(WakeScaleConfig(calib_version="cal-v2"))
        b_a = norm_a.accumulate_bucket([_rec(0, 1000.0, calib="cal-v1")])
        b_b = norm_b.accumulate_bucket([_rec(1, 2000.0, calib="cal-v2")])
        with self.assertRaises(WakeNormError):
            norm_a.merge_buckets([b_a, b_b])

    def test_invalid_config_rejected(self) -> None:
        with self.assertRaises(WakeNormError):
            WakeMaskNormalizer(WakeScaleConfig(softmax_temp=0.0))
