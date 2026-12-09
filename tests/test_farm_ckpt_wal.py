"""Unit tests for SQLite WAL checkpoint store, optimistic locking, and rollback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from offshore_wake_reduce.farm_ckpt_wal import (
    CalibrationRule,
    CheckpointWalError,
    FarmCkptWalStore,
    OptimisticLockConflictError,
    ShardCommitRequest,
    StaleCalibrationCommitError,
)
from offshore_wake_reduce.yaw_accum_step import YawParamState


class TestFarmCkptWal(unittest.TestCase):
    def test_wal_journal_mode_enabled_on_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "farm.sqlite"
            store = FarmCkptWalStore(db_path=db_file)
            try:
                self.assertEqual(store.journal_mode(), "wal")
                snap = store.ensure_initialized()
                self.assertEqual(snap.lock_rev, 1)
                self.assertEqual(snap.calib_version, "cal-v1.0.0")
            finally:
                store.close()

    def test_optimistic_lock_and_idempotent_commit(self) -> None:
        store = FarmCkptWalStore(":memory:")
        try:
            snap = store.ensure_initialized()
            next_state = YawParamState(
                calib_version=snap.calib_version,
                epoch_id=snap.epoch_id,
                step_count=1,
                weights=(0.46, 0.29, -0.14, -0.24),
                velocity=(0.01, -0.01, 0.01, 0.01),
            )
            req = ShardCommitRequest(
                farm_id=snap.farm_id,
                idempotency_key="idem-001",
                shard_id="shard-01",
                calib_version=snap.calib_version,
                epoch_id=snap.epoch_id,
                expected_lock_rev=snap.lock_rev,
                next_state=next_state,
                delta_weights=(0.01, -0.01, 0.01, 0.01),
                applied_weight=4.0,
                committed_ts_ms=1_700_000_001_000,
            )
            r1 = store.commit_shard_step(req)
            self.assertFalse(r1.deduplicated)
            self.assertEqual(r1.lock_rev, 2)

            r_dup = store.commit_shard_step(req)
            self.assertTrue(r_dup.deduplicated)
            self.assertEqual(r_dup.lock_rev, 2)

            stale_req = ShardCommitRequest(
                farm_id=snap.farm_id,
                idempotency_key="idem-002",
                shard_id="shard-02",
                calib_version=snap.calib_version,
                epoch_id=snap.epoch_id,
                expected_lock_rev=1,
                next_state=next_state,
                delta_weights=(0.01, 0.0, 0.0, 0.0),
                applied_weight=2.0,
                committed_ts_ms=1_700_000_002_000,
            )
            with self.assertRaises(OptimisticLockConflictError):
                store.commit_shard_step(stale_req)
        finally:
            store.close()

    def test_late_shard_retraction_and_wal_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "retract.sqlite"
            store = FarmCkptWalStore(db_path=db_file)
            snap = store.ensure_initialized()
            delta = (0.04, -0.02, 0.01, 0.03)
            new_w = tuple(a + b for a, b in zip(snap.weights, delta))
            req = ShardCommitRequest(
                farm_id=snap.farm_id,
                idempotency_key="late-key",
                shard_id="shard-late",
                calib_version=snap.calib_version,
                epoch_id=snap.epoch_id,
                expected_lock_rev=snap.lock_rev,
                next_state=YawParamState(snap.calib_version, snap.epoch_id, 1, (new_w[0], new_w[1], new_w[2], new_w[3])),
                delta_weights=delta,
                applied_weight=3.0,
                committed_ts_ms=1_700_000_005_000,
            )
            receipt = store.commit_shard_step(req)
            retracted = store.retract_shard(snap.farm_id, "late-key", expected_lock_rev=receipt.lock_rev)
            store.close()

            reopened = FarmCkptWalStore(db_path=db_file)
            try:
                loaded = reopened.load_checkpoint(snap.farm_id)
                for a, b in zip(loaded.weights, snap.weights):
                    self.assertAlmostEqual(a, b, places=12)
                self.assertEqual(loaded.lock_rev, retracted.new_lock_rev)
            finally:
                reopened.close()

    def test_rollback_isolates_stale_accumulators(self) -> None:
        store = FarmCkptWalStore(":memory:")
        try:
            s0 = store.ensure_initialized()
            store.register_calibration(
                CalibrationRule(farm_id=s0.farm_id, calib_version="cal-v2.0.0", scale_factor=1.1),
                activate=True,
            )
            s_v2 = store.load_checkpoint(s0.farm_id)
            self.assertEqual(s_v2.calib_version, "cal-v2.0.0")

            next_v2 = YawParamState("cal-v2.0.0", s_v2.epoch_id, 1, (0.55, 0.35, -0.1, -0.2), (0.1, 0.1, 0.1, 0.1))
            r_v2 = store.commit_shard_step(
                ShardCommitRequest(
                    farm_id=s0.farm_id,
                    idempotency_key="v2-commit",
                    shard_id="s-v2",
                    calib_version="cal-v2.0.0",
                    epoch_id=s_v2.epoch_id,
                    expected_lock_rev=s_v2.lock_rev,
                    next_state=next_v2,
                    delta_weights=(0.10, 0.05, 0.05, 0.05),
                    applied_weight=5.0,
                    committed_ts_ms=1_700_000_010_000,
                )
            )

            rb = store.rollback_calibration(s0.farm_id, "cal-v1.0.0", expected_lock_rev=r_v2.lock_rev)
            self.assertEqual(rb.restored_rule.calib_version, "cal-v1.0.0")
            self.assertEqual(rb.checkpoint.velocity, (0.0, 0.0, 0.0, 0.0))
            self.assertGreater(rb.checkpoint.epoch_id, s_v2.epoch_id)
            self.assertEqual(rb.invalidated_commits, 1)
            for a, b in zip(rb.checkpoint.weights, s0.weights):
                self.assertAlmostEqual(a, b, places=12)
        finally:
            store.close()

    def test_stale_calibration_commit_rejected(self) -> None:
        store = FarmCkptWalStore(":memory:")
        try:
            s0 = store.ensure_initialized()
            store.register_calibration(CalibrationRule(farm_id=s0.farm_id, calib_version="cal-v2.0.0"), activate=True)
            s_cur = store.load_checkpoint(s0.farm_id)
            with self.assertRaises(StaleCalibrationCommitError):
                store.commit_shard_step(
                    ShardCommitRequest(
                        farm_id=s0.farm_id,
                        idempotency_key="stale-cal",
                        shard_id="s-old",
                        calib_version="cal-v1.0.0",
                        epoch_id=1,
                        expected_lock_rev=s_cur.lock_rev,
                        next_state=YawParamState("cal-v1.0.0", 1, 1),
                        delta_weights=(0.0, 0.0, 0.0, 0.0),
                        applied_weight=1.0,
                        committed_ts_ms=1_700_000_020_000,
                    )
                )
        finally:
            store.close()

    def test_double_retraction_rejected(self) -> None:
        store = FarmCkptWalStore(":memory:")
        try:
            s0 = store.ensure_initialized()
            r1 = store.commit_shard_step(
                ShardCommitRequest(
                    farm_id=s0.farm_id,
                    idempotency_key="k1",
                    shard_id="s1",
                    calib_version=s0.calib_version,
                    epoch_id=s0.epoch_id,
                    expected_lock_rev=s0.lock_rev,
                    next_state=YawParamState(s0.calib_version, s0.epoch_id, 1),
                    delta_weights=(0.0, 0.0, 0.0, 0.0),
                    applied_weight=1.0,
                    committed_ts_ms=100,
                )
            )
            ret = store.retract_shard(s0.farm_id, "k1", expected_lock_rev=r1.lock_rev)
            with self.assertRaises(CheckpointWalError):
                store.retract_shard(s0.farm_id, "k1", expected_lock_rev=ret.new_lock_rev)
        finally:
            store.close()

    def test_rollback_unknown_version_raises(self) -> None:
        store = FarmCkptWalStore(":memory:")
        try:
            s0 = store.ensure_initialized()
            with self.assertRaises(CheckpointWalError):
                store.rollback_calibration(s0.farm_id, "cal-missing", expected_lock_rev=s0.lock_rev)
        finally:
            store.close()
