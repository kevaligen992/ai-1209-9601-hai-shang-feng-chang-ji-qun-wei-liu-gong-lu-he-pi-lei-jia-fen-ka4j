"""Unit tests for SCADA shard intake, masking, and causal window gating."""

from __future__ import annotations

import math
import unittest

from offshore_wake_reduce.nacelle_intake import (
    IntakePolicy,
    IntakeValidationError,
    NacelleIntakeService,
    ScadaSlotSample,
)


def _sample(
    turbine_id: str = "WTG-01",
    shard_id: str = "shard-a",
    slot_index: int = 0,
    timestamp_ms: int = 1_700_000_001_000,
    wind: float = 10.5,
    power: float = 2100.0,
    ti: float = 0.12,
    yaw: float = 2.5,
    slot_active: bool = True,
    is_padding: bool = False,
) -> ScadaSlotSample:
    return ScadaSlotSample(
        turbine_id=turbine_id,
        shard_id=shard_id,
        slot_index=slot_index,
        timestamp_ms=timestamp_ms,
        wind_speed_mps=wind,
        active_power_kw=power,
        turbulence_intensity=ti,
        yaw_error_deg=yaw,
        slot_active=slot_active,
        is_padding=is_padding,
    )


class TestNacelleIntake(unittest.TestCase):
    def test_canonical_sorting_order_invariant(self) -> None:
        svc = NacelleIntakeService(IntakePolicy(micro_batch_size=2))
        s1 = _sample("WTG-02", "shard-b", 1, 1000)
        s2 = _sample("WTG-01", "shard-a", 0, 1000)
        s3 = _sample("WTG-01", "shard-a", 0, 2000)
        slices, report = svc.ingest_and_slice([s3, s1, s2])
        self.assertEqual(report.accepted_active, 3)
        ordered_keys = [rec.canonical_key() for sl in slices for rec in sl.records]
        self.assertEqual(ordered_keys, [s2.canonical_key(), s1.canonical_key(), s3.canonical_key()])

    def test_padding_and_curtailed_mask_isolation(self) -> None:
        svc = NacelleIntakeService(IntakePolicy(sentinel_power_kw=-9999.0))
        active = _sample("WTG-01", slot_index=0, power=2400.0)
        padded = _sample("WTG-02", slot_index=1, power=3100.0, is_padding=True)
        offline = _sample("WTG-03", slot_index=2, power=1800.0, slot_active=False)
        sentinel = _sample("WTG-04", slot_index=3, power=-9999.0)
        records, report = svc.gate_causal_window([active, padded, offline, sentinel])
        self.assertEqual(report.accepted_active, 1)
        self.assertEqual(report.masked_slots, 3)
        for rec in records[1:]:
            self.assertTrue(rec.is_masked)
            self.assertEqual(rec.effective_weight, 0.0)
            self.assertEqual(rec.active_power_kw, 0.0)
            self.assertEqual(rec.wind_speed_mps, 0.0)

    def test_future_window_leakage_fence(self) -> None:
        svc = NacelleIntakeService(IntakePolicy(cutoff_ts_ms=5000, window_span_ms=3000))
        stale = _sample("WTG-01", timestamp_ms=1500)
        in_win = _sample("WTG-02", timestamp_ms=4000)
        future = _sample("WTG-03", timestamp_ms=5001)
        records, report = svc.gate_causal_window([stale, in_win, future])
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].turbine_id, "WTG-02")
        self.assertEqual(report.future_gated, 1)
        self.assertEqual(report.stale_window_gated, 1)

    def test_strict_future_reject_raises(self) -> None:
        svc = NacelleIntakeService(IntakePolicy(cutoff_ts_ms=5000, strict_future_reject=True))
        with self.assertRaises(IntakeValidationError):
            svc.gate_causal_window([_sample(timestamp_ms=6000)])

    def test_non_finite_sensor_values_masked(self) -> None:
        svc = NacelleIntakeService()
        nan_sample = _sample("WTG-01", power=math.nan)
        inf_sample = _sample("WTG-02", wind=math.inf)
        records, report = svc.gate_causal_window([nan_sample, inf_sample])
        self.assertEqual(report.accepted_active, 0)
        self.assertEqual(report.masked_slots, 2)
        self.assertEqual(report.reasons.get("non_finite_sensor"), 2)

    def test_partition_by_shard_preserves_order(self) -> None:
        svc = NacelleIntakeService()
        items = [
            _sample("WTG-02", "shard-b", 1, 2000),
            _sample("WTG-01", "shard-a", 0, 1000),
            _sample("WTG-03", "shard-b", 0, 1000),
        ]
        records, _ = svc.gate_causal_window(items)
        parts = svc.partition_by_shard(records)
        self.assertEqual(list(parts.keys()), ["shard-a", "shard-b"])
        self.assertEqual([r.turbine_id for r in parts["shard-b"]], ["WTG-03", "WTG-02"])

    def test_invalid_policy_raises_validation_error(self) -> None:
        with self.assertRaises(IntakeValidationError):
            NacelleIntakeService(IntakePolicy(micro_batch_size=0))
