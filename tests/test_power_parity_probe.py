"""Unit tests for cross-topology parity verification and tracemalloc memory probe."""

from __future__ import annotations

import unittest

from offshore_wake_reduce.coordinator import build_synthetic_scada_stream
from offshore_wake_reduce.power_parity_probe import (
    ParityProbeConfig,
    ParityProbeError,
    PowerParityProbeService,
)


class TestPowerParityProbe(unittest.TestCase):
    def test_single_micro_full_shuffle_exact_parity(self) -> None:
        probe = PowerParityProbeService(ParityProbeConfig(micro_batch_size=3, abs_tol=1e-11))
        samples = build_synthetic_scada_stream(count=15, include_anomalies=False)
        report = probe.verify_parity(samples)
        self.assertTrue(report.passed)
        self.assertLessEqual(report.max_power_diff, 1e-11)
        self.assertLessEqual(report.max_weight_diff, 1e-11)
        modes = {r.topology_name for r in report.runs}
        self.assertEqual(modes, {"single", "micro", "full", "shuffled", "sharded", "padded"})

    def test_padded_vs_unpadded_zero_contribution(self) -> None:
        probe = PowerParityProbeService(ParityProbeConfig(micro_batch_size=4, abs_tol=1e-11))
        samples = build_synthetic_scada_stream(count=12, include_anomalies=False)
        report = probe.verify_parity(samples)
        self.assertTrue(report.padding_zero_verified)
        padded = next(r for r in report.runs if r.topology_name == "padded")
        single = next(r for r in report.runs if r.topology_name == "single")
        self.assertEqual(padded.active_count, single.active_count)
        self.assertEqual(padded.masked_count, 3)
        self.assertAlmostEqual(padded.reduced_power_sum, single.reduced_power_sum, places=11)

    def test_linear_memory_footprint_probe(self) -> None:
        probe = PowerParityProbeService(ParityProbeConfig(max_growth_factor=3.5))
        mem = probe.probe_linear_memory(small_n=120, large_n=960)
        self.assertTrue(mem.linear_bounded)
        self.assertLessEqual(mem.growth_ratio, 3.5)

    def test_parity_with_causal_cutoff_consistent(self) -> None:
        probe = PowerParityProbeService(ParityProbeConfig(micro_batch_size=2))
        samples = build_synthetic_scada_stream(count=10, include_anomalies=False)
        cutoff = samples[6].timestamp_ms
        report = probe.verify_parity(samples, cutoff_ts_ms=cutoff)
        self.assertTrue(report.passed)
        for run in report.runs:
            self.assertEqual(run.active_count, 7)

    def test_empty_samples_rejected(self) -> None:
        probe = PowerParityProbeService()
        with self.assertRaises(ParityProbeError):
            probe.verify_parity([])

    def test_invalid_probe_config_rejected(self) -> None:
        with self.assertRaises(ParityProbeError):
            PowerParityProbeService(ParityProbeConfig(max_growth_factor=1.0))
