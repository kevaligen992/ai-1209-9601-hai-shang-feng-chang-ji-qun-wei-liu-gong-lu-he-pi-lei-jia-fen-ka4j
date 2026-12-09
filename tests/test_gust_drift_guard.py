"""Unit tests for gust anomaly attenuation, bounded trust weights, and version fences."""

from __future__ import annotations

import math
import unittest

from offshore_wake_reduce.gust_drift_guard import (
    DriftFenceConfig,
    DriftGuardError,
    GustDriftGuardService,
)
from offshore_wake_reduce.turbine_shard_sum import (
    CompensatedScalar,
    ShardReductionVector,
)
from offshore_wake_reduce.wake_mask_norm import WakeScaleStats


def _baseline(zero_var: bool = False) -> WakeScaleStats:
    return WakeScaleStats(
        calib_version="cal-v1.0.0",
        active_count=8,
        total_weight=8.0,
        mean_power_kw=2000.0,
        var_power_kw=0.0 if zero_var else 1600.0,
        std_power_kw=0.0 if zero_var else 40.0,
        mean_wind_mps=10.5,
        var_wind_mps=0.0 if zero_var else 4.0,
        std_wind_mps=0.0 if zero_var else 2.0,
        zero_variance_fallback=zero_var,
        empty_bucket=False,
    )


def _vec(
    shard_id: str,
    wind_sum: float = 1.0,
    flux_sum: float = 0.5,
    w: float = 2.0,
    calib: str = "cal-v1.0.0",
) -> ShardReductionVector:
    return ShardReductionVector(
        shard_id=shard_id,
        calib_version=calib,
        active_count=2 if w > 0.0 else 0,
        masked_count=0,
        weight_sum=CompensatedScalar(w, 0.0),
        norm_power_sum=CompensatedScalar(0.4, 0.0),
        norm_wind_sum=CompensatedScalar(wind_sum, 0.0),
        turbulence_flux_sum=CompensatedScalar(flux_sum, 0.0),
        yaw_torque_sum=CompensatedScalar(0.1, 0.0),
        turbine_keys=("WTG-01",),
    )


class TestGustDriftGuard(unittest.TestCase):
    def test_stale_calibration_version_fence(self) -> None:
        guard = GustDriftGuardService(DriftFenceConfig(active_calib_version="cal-v2.0.0"))
        stale = _vec("shard-stale", calib="cal-v1.0.0")
        res = guard.evaluate_shard(stale, _baseline())
        self.assertFalse(res.accepted)
        self.assertEqual(res.reason, "stale_calibration_version")
        self.assertEqual(res.assigned_scale, 0.0)

    def test_extreme_turbulence_weight_overflow_underflow(self) -> None:
        guard = GustDriftGuardService()
        huge = guard.compute_bounded_trust({"s1": 5000.0, "s2": 4999.0})
        self.assertAlmostEqual(sum(huge.values()), 1.0, places=12)
        for val in huge.values():
            self.assertTrue(math.isfinite(val))

        tiny = guard.compute_bounded_trust({"s1": -5000.0, "s2": -5001.0})
        self.assertAlmostEqual(sum(tiny.values()), 1.0, places=12)
        self.assertGreater(tiny["s1"], 0.0)

    def test_gust_outlier_shard_is_attenuated(self) -> None:
        guard = GustDriftGuardService(DriftFenceConfig(gust_z_threshold=3.0, gust_min_weight=0.2))
        nominal = _vec("s-nom", wind_sum=1.0, flux_sum=0.5, w=2.0)
        outlier = _vec("s-gust", wind_sum=25.0, flux_sum=18.0, w=2.0)
        report = guard.evaluate_batch([nominal, outlier], _baseline())
        self.assertEqual(report.shard_scales["s-nom"], 1.0)
        self.assertLess(report.shard_scales["s-gust"], 1.0)
        self.assertGreaterEqual(report.shard_scales["s-gust"], 0.2)
        self.assertIn("s-gust", report.outlier_shards)

    def test_future_shard_timestamp_gated(self) -> None:
        guard = GustDriftGuardService(DriftFenceConfig(max_cutoff_ts_ms=10_000))
        report = guard.evaluate_batch(
            [_vec("s-ok"), _vec("s-future")],
            _baseline(),
            shard_timestamps={"s-ok": 9_000, "s-future": 10_001},
        )
        self.assertIn("s-future", report.rejected_shards)
        self.assertEqual(report.shard_scales["s-future"], 0.0)

    def test_zero_variance_baseline_handled_safely(self) -> None:
        guard = GustDriftGuardService()
        res = guard.evaluate_shard(_vec("s-0", wind_sum=0.0, flux_sum=0.2), _baseline(zero_var=True))
        self.assertTrue(res.accepted)
        self.assertTrue(math.isfinite(res.gust_z_score))

    def test_invalid_fence_config_raises(self) -> None:
        with self.assertRaises(DriftGuardError):
            GustDriftGuardService(DriftFenceConfig(gust_min_weight=0.0))
