"""Integration tests for coordinator rally barriers, whole-batch parity, and recovery."""

from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path

from offshore_wake_reduce.coordinator import (
    FarmCoordinator,
    build_synthetic_scada_stream,
    sample_from_dict,
    sample_to_dict,
)
from offshore_wake_reduce.farm_ckpt_wal.contracts import StaleCalibrationCommitError
from offshore_wake_reduce.tide_rally_gate import (
    BATCH_SETTLED,
    BATCH_WAITING,
    ShardManifest,
    ShardManifestConflictError,
    TideRallyError,
)


def _partition(samples, shard_count: int) -> dict[str, list]:
    parts = {f"shard-{idx:02d}": [] for idx in range(shard_count)}
    for sample in samples:
        parts[f"shard-{sample.slot_index % shard_count:02d}"].append(sample)
    return parts


class TestRallyCoordinator(unittest.TestCase):
    def test_no_ledger_entry_until_all_shards_arrive(self) -> None:
        coord = FarmCoordinator(":memory:")
        try:
            samples = build_synthetic_scada_stream(count=12)
            parts = _partition(samples, 3)
            manifest = ShardManifest(
                batch_id="round-1", farm_id=coord.farm_id, expected_shard_count=3
            )
            ids = list(parts)
            coord.submit_rally_shard(manifest, ids[2], "k2", parts[ids[2]])
            coord.submit_rally_shard(manifest, ids[0], "k0", parts[ids[0]])
            state = coord.gate.get_state(coord.farm_id, "round-1")
            self.assertEqual(state.status, BATCH_WAITING)
            ledger_rows = coord.store._conn.execute(
                "SELECT COUNT(*) AS c FROM shard_commit_log"
            ).fetchone()["c"]
            self.assertEqual(ledger_rows, 0)
            self.assertIsNone(coord.rally_store.get_settlement(coord.farm_id, "round-1"))
        finally:
            coord.close()

    def test_out_of_order_settlement_matches_whole_batch(self) -> None:
        samples = build_synthetic_scada_stream(count=24)
        parts = _partition(samples, 4)

        rally_coord = FarmCoordinator(":memory:")
        try:
            manifest = ShardManifest(
                batch_id="round-1", farm_id=rally_coord.farm_id, expected_shard_count=4
            )
            for sid in reversed(list(parts)):
                rally_coord.submit_rally_shard(manifest, sid, f"k-{sid}", parts[sid])
            settlement = rally_coord.rally_store.get_settlement(rally_coord.farm_id, "round-1")
            self.assertIsNotNone(settlement)
            self.assertEqual(settlement.status, BATCH_SETTLED)
        finally:
            rally_coord.close()

        whole_coord = FarmCoordinator(":memory:")
        try:
            whole = whole_coord.process_and_commit(samples, "whole", "whole")
            for a, b in zip(whole["commit"]["weights"], settlement.weights):
                self.assertAlmostEqual(a, b, places=14)
            self.assertEqual(whole["commit"]["step_count"], settlement.step_count)
            self.assertAlmostEqual(
                whole["step"]["applied_weight"], settlement.applied_weight, places=14
            )
        finally:
            whole_coord.close()

    def test_single_ledger_row_and_single_settlement_under_repeated_sweeps(self) -> None:
        coord = FarmCoordinator(":memory:")
        try:
            samples = build_synthetic_scada_stream(count=8)
            parts = _partition(samples, 2)
            manifest = ShardManifest(
                batch_id="round-1", farm_id=coord.farm_id, expected_shard_count=2
            )
            for sid, part in parts.items():
                coord.submit_rally_shard(manifest, sid, f"k-{sid}", part)
            for _ in range(3):
                coord.settle_rally_batches()
            ledger_rows = coord.store._conn.execute(
                "SELECT COUNT(*) AS c FROM shard_commit_log WHERE idempotency_key = ?",
                (coord.rally_settlement_key(coord.farm_id, "round-1"),),
            ).fetchone()["c"]
            self.assertEqual(ledger_rows, 1)
            self.assertEqual(len(coord.rally_store.list_settlements(coord.farm_id)), 1)
        finally:
            coord.close()

    def test_restart_retry_adds_no_ledger_or_shard_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "restart.sqlite"
            samples = build_synthetic_scada_stream(count=9)
            parts = _partition(samples, 3)
            manifest = ShardManifest(
                batch_id="round-1", farm_id="NORTH-ARRAY-04", expected_shard_count=3
            )

            first = FarmCoordinator(db_file)
            try:
                first.submit_rally_shard(manifest, "shard-00", "k-00", parts["shard-00"])
                first.submit_rally_shard(manifest, "shard-01", "k-01", parts["shard-01"])
            finally:
                first.close()

            second = FarmCoordinator(db_file)
            try:
                # Crash recovery: retry a shard already durably received.
                retry = second.submit_rally_shard(
                    manifest, "shard-00", "k-00", parts["shard-00"]
                )
                self.assertEqual(retry["intake"]["intake_status"], "DUPLICATE")
                self.assertEqual(
                    second.rally_store.count_shard_rows(second.farm_id, "round-1"), 2
                )
                # Deliver the final shard.
                second.submit_rally_shard(
                    manifest, "shard-02", "k-02", parts["shard-02"]
                )
                settlement = second.rally_store.get_settlement(second.farm_id, "round-1")
                self.assertIsNotNone(settlement)

                # Another retry after settlement must not mutate the ledger.
                ledger_before = second.store._conn.execute(
                    "SELECT COUNT(*) AS c FROM shard_commit_log"
                ).fetchone()["c"]
                with self.assertRaises(TideRallyError):
                    second.submit_rally_shard(
                        manifest, "shard-01", "k-01", parts["shard-01"]
                    )
                ledger_after = second.store._conn.execute(
                    "SELECT COUNT(*) AS c FROM shard_commit_log"
                ).fetchone()["c"]
                self.assertEqual(ledger_before, ledger_after)
            finally:
                second.close()

    def test_mutated_payload_on_retry_is_conflict(self) -> None:
        coord = FarmCoordinator(":memory:")
        try:
            samples = build_synthetic_scada_stream(count=6)
            parts = _partition(samples, 2)
            manifest = ShardManifest(
                batch_id="round-1", farm_id=coord.farm_id, expected_shard_count=2
            )
            sid = "shard-00"
            coord.submit_rally_shard(manifest, sid, "k-00", parts[sid])
            mutated = list(parts[sid])
            mutated[0] = mutated[0].__class__(**{**sample_to_dict(mutated[0]), "active_power_kw": 7.0})
            with self.assertRaises(ShardManifestConflictError):
                coord.submit_rally_shard(manifest, sid, "k-00", mutated)
        finally:
            coord.close()

    def test_independent_batch_settles_while_blocked_batch_waits(self) -> None:
        coord = FarmCoordinator(":memory:")
        try:
            samples = build_synthetic_scada_stream(count=8)
            solo_manifest = ShardManifest(
                batch_id="solo", farm_id=coord.farm_id, expected_shard_count=1,
                round_seq=0, settle_lane="lane-alpha",
            )
            coord.submit_rally_shard(solo_manifest, "s1", "sk-s1", samples[:4])

            blocked_manifest = ShardManifest(
                batch_id="blocked", farm_id=coord.farm_id, expected_shard_count=2,
                round_seq=0, settle_lane="lane-beta",
                depends_on_batch_ids=("never-arrives",),
            )
            coord.submit_rally_shard(blocked_manifest, "b1", "bk-b1", samples[4:])

            sweep = {r.batch_id: r for r in coord.settle_rally_batches()}
            self.assertIsNotNone(sweep["solo"].lock_rev)
            self.assertTrue(sweep["blocked"].blocked_by_batch_ids)
            self.assertIsNone(sweep["blocked"].lock_rev)
        finally:
            coord.close()

    def test_concurrent_shard_submissions_settle_once(self) -> None:
        coord = FarmCoordinator(":memory:")
        try:
            shard_count = 6
            samples = build_synthetic_scada_stream(count=30)
            parts = _partition(samples, shard_count)
            manifest = ShardManifest(
                batch_id="concurrent", farm_id=coord.farm_id, expected_shard_count=shard_count
            )
            errors: list[Exception] = []

            def worker(sid: str) -> None:
                try:
                    coord.submit_rally_shard(manifest, sid, f"k-{sid}", parts[sid])
                except Exception as exc:  # pragma: no cover - surfaced via assertion
                    errors.append(exc)

            threads = [threading.Thread(target=worker, args=(sid,)) for sid in parts]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(errors, [])
            settlement = coord.rally_store.get_settlement(coord.farm_id, "concurrent")
            self.assertIsNotNone(settlement)
            ledger_rows = coord.store._conn.execute(
                "SELECT COUNT(*) AS c FROM shard_commit_log"
            ).fetchone()["c"]
            self.assertEqual(ledger_rows, 1)
        finally:
            coord.close()

    def test_calibration_change_fences_open_batch_without_half_settlement(self) -> None:
        coord = FarmCoordinator(":memory:")
        try:
            samples = build_synthetic_scada_stream(count=8)
            parts = _partition(samples, 2)
            manifest = ShardManifest(
                batch_id="fenced", farm_id=coord.farm_id, expected_shard_count=2
            )
            coord.submit_rally_shard(manifest, "shard-00", "k-00", parts["shard-00"])
            coord.promote_calibration("cal-v9.0.0", scale_factor=1.1, offset_kw=5.0)
            with self.assertRaises(StaleCalibrationCommitError):
                coord.submit_rally_shard(manifest, "shard-01", "k-01", parts["shard-01"])
            # Assembly is retained and the round never reached the ledger.
            state = coord.gate.get_state(coord.farm_id, "fenced")
            self.assertTrue(state.is_complete)
            self.assertEqual(state.status, BATCH_WAITING)
            self.assertIsNone(coord.rally_store.get_settlement(coord.farm_id, "fenced"))
            ledger_rows = coord.store._conn.execute(
                "SELECT COUNT(*) AS c FROM shard_commit_log"
            ).fetchone()["c"]
            self.assertEqual(ledger_rows, 0)
        finally:
            coord.close()

    def test_fenced_batch_does_not_starve_independent_batch(self) -> None:
        coord = FarmCoordinator(":memory:")
        try:
            samples = build_synthetic_scada_stream(count=8)
            parts = _partition(samples, 2)
            stale_manifest = ShardManifest(
                batch_id="stale-round", farm_id=coord.farm_id, expected_shard_count=2,
                settle_lane="lane-1",
            )
            coord.submit_rally_shard(
                stale_manifest, "shard-00", "stale-00", parts["shard-00"]
            )
            coord.promote_calibration("cal-v9.0.0", scale_factor=1.1, offset_kw=5.0)
            # Re-tag the second stale shard to the old version; fence trips on completion.
            with self.assertRaises(StaleCalibrationCommitError):
                coord.submit_rally_shard(
                    stale_manifest, "shard-01", "stale-01", parts["shard-01"]
                )

            # A fresh batch on an independent lane still settles in the same sweep.
            fresh_samples = [
                s.__class__(**{**s.__dict__, "calib_version": "cal-v9.0.0"})
                for s in build_synthetic_scada_stream(count=4)
            ]
            fresh_manifest = ShardManifest(
                batch_id="fresh-round", farm_id=coord.farm_id, expected_shard_count=1,
                settle_lane="lane-2",
            )
            coord.submit_rally_shard(fresh_manifest, "f1", "fresh-1", fresh_samples)
            sweep = {r.batch_id: r for r in coord.settle_rally_batches()}
            self.assertTrue(
                any("stale_calibration_fence" in b for b in sweep["stale-round"].blocked_by_batch_ids)
            )
            self.assertIsNotNone(sweep["fresh-round"].lock_rev)
        finally:
            coord.close()

    def test_sample_round_trip_is_stable(self) -> None:
        sample = build_synthetic_scada_stream(count=1)[0]
        restored = sample_from_dict(sample_to_dict(sample))
        self.assertEqual(restored, sample)

    def test_rally_replay_scenario_passes(self) -> None:
        coord = FarmCoordinator(":memory:")
        try:
            report = coord.run_rally_replay()
            self.assertTrue(report["held_out_of_ledger_until_complete"])
            self.assertTrue(report["retry_deduplicated"])
            self.assertTrue(report["retry_created_no_new_shard_row"])
            self.assertTrue(report["settled_exactly_once"])
            self.assertLessEqual(report["max_vs_whole_batch_weight_diff"], 1e-11)
            self.assertTrue(report["independent_batch_settled"])
            self.assertTrue(report["blocked_batch_held"])
        finally:
            coord.close()

    def test_rally_budget_within_three_times_whole_batch(self) -> None:
        coord = FarmCoordinator(":memory:")
        try:
            report = coord.run_rally_budget_bench(items=400, shard_count=8)
            self.assertLessEqual(report["elapsed_ratio"], 3.0)
            self.assertLessEqual(report["peak_memory_ratio"], 3.0)
            self.assertTrue(report["within_budget"])
        finally:
            coord.close()

    def test_randomized_out_of_order_delivery_with_retries_matches_whole_batch(self) -> None:
        import random

        rng = random.Random(20261209)
        shard_count = 6
        samples = build_synthetic_scada_stream(count=48)
        parts = _partition(samples, shard_count)
        ids = list(parts)

        rally_coord = FarmCoordinator(":memory:")
        try:
            manifest = ShardManifest(
                batch_id="random-round", farm_id=rally_coord.farm_id,
                expected_shard_count=shard_count, expected_shard_ids=tuple(ids),
            )
            shuffled = list(ids)
            rng.shuffle(shuffled)
            delivered = set()
            for sid in shuffled:
                rally_coord.submit_rally_shard(manifest, sid, f"rk-{sid}", parts[sid])
                delivered.add(sid)
                # Randomly redeliver an already-sent shard while the round is still open.
                if len(delivered) < shard_count and rng.random() < 0.5:
                    retry_sid = rng.choice(list(delivered))
                    retry = rally_coord.submit_rally_shard(
                        manifest, retry_sid, f"rk-{retry_sid}", parts[retry_sid]
                    )
                    self.assertEqual(retry["intake"]["intake_status"], "DUPLICATE")
            settlement = rally_coord.rally_store.get_settlement(
                rally_coord.farm_id, "random-round"
            )
            self.assertIsNotNone(settlement)
            self.assertEqual(
                rally_coord.rally_store.count_shard_rows(rally_coord.farm_id, "random-round"),
                shard_count,
            )
        finally:
            rally_coord.close()

        whole_coord = FarmCoordinator(":memory:")
        try:
            whole = whole_coord.process_and_commit(samples, "whole-random", "whole")
            for a, b in zip(whole["commit"]["weights"], settlement.weights):
                self.assertAlmostEqual(a, b, places=14)
        finally:
            whole_coord.close()


if __name__ == "__main__":
    unittest.main()
