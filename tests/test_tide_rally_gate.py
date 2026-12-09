"""Unit tests for the tide rally gate: durable assembly, dedup, and adjudication."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from offshore_wake_reduce.tide_rally_gate import (
    BATCH_SETTLED,
    BATCH_WAITING,
    BatchManifestConflictError,
    ShardManifest,
    ShardManifestConflictError,
    TideRallyError,
    TideRallyGateService,
    TideRallyStore,
    canonical_payload_hash,
)


def _manifest(batch_id: str = "round-A", count: int = 3, lane: str = "lane-1", seq: int = 0,
              deps: tuple[str, ...] = (), expected_ids: tuple[str, ...] = ()) -> ShardManifest:
    return ShardManifest(
        batch_id=batch_id, farm_id="FARM-1", expected_shard_count=count,
        round_seq=seq, settle_lane=lane, depends_on_batch_ids=deps, expected_shard_ids=expected_ids,
    )


class TestTideRallyStore(unittest.TestCase):
    def setUp(self) -> None:
        self.store = TideRallyStore(":memory:", default_farm_id="FARM-1")
        self.gate = TideRallyGateService(self.store)

    def tearDown(self) -> None:
        self.store.close()

    def test_partial_batch_is_held_and_completes_out_of_order(self) -> None:
        manifest = _manifest(expected_ids=("s1", "s2", "s3"))
        r2 = self.gate.submit_shard(manifest, "s2", "k2", [{"v": 2}], 1)
        self.assertEqual(r2.intake_status, "RECEIVED")
        self.assertFalse(r2.batch_complete)
        state = self.gate.get_state("FARM-1", "round-A")
        self.assertEqual(state.status, BATCH_WAITING)
        self.assertEqual(state.missing_shard_ids, ("s1", "s3"))

        r3 = self.gate.submit_shard(manifest, "s3", "k3", [{"v": 3}], 1)
        r1 = self.gate.submit_shard(manifest, "s1", "k1", [{"v": 1}], 1)
        self.assertTrue(r1.batch_complete)
        state = self.gate.get_state("FARM-1", "round-A")
        self.assertTrue(state.is_complete)
        self.assertEqual(state.received_shard_ids, ("s1", "s2", "s3"))

    def test_retried_shard_is_deduplicated_without_new_row(self) -> None:
        manifest = _manifest(count=2)
        self.gate.submit_shard(manifest, "s1", "k1", [{"v": 1}], 1)
        rows_after_first = self.store.count_shard_rows("FARM-1", "round-A")
        retry = self.gate.submit_shard(manifest, "s1", "k1", [{"v": 1}], 1)
        self.assertEqual(retry.intake_status, "DUPLICATE")
        self.assertEqual(retry.duplicate_attempts, 1)
        self.assertEqual(
            self.store.count_shard_rows("FARM-1", "round-A"), rows_after_first
        )

    def test_retried_shard_with_mutated_payload_is_rejected(self) -> None:
        manifest = _manifest(count=2)
        self.gate.submit_shard(manifest, "s1", "k1", [{"v": 1}], 1)
        with self.assertRaises(ShardManifestConflictError):
            self.gate.submit_shard(manifest, "s1", "k1", [{"v": 999}], 1)

    def test_redeclared_batch_with_conflicting_manifest_rejected(self) -> None:
        self.gate.submit_shard(_manifest(count=2), "s1", "k1", [], 0)
        with self.assertRaises(BatchManifestConflictError):
            self.gate.submit_shard(_manifest(count=3), "s2", "k2", [], 0)

    def test_payload_hash_is_order_independent_for_key_sets(self) -> None:
        self.assertEqual(
            canonical_payload_hash({"a": 1, "b": 2}),
            canonical_payload_hash({"b": 2, "a": 1}),
        )
        self.assertNotEqual(
            canonical_payload_hash({"a": 1}), canonical_payload_hash({"a": 2})
        )

    def test_invalid_manifest_rejected(self) -> None:
        with self.assertRaises(TideRallyError):
            ShardManifest(batch_id="", farm_id="FARM-1", expected_shard_count=1).validate()
        with self.assertRaises(TideRallyError):
            ShardManifest(batch_id="b", farm_id="FARM-1", expected_shard_count=0).validate()
        with self.assertRaises(TideRallyError):
            ShardManifest(
                batch_id="b", farm_id="FARM-1", expected_shard_count=2,
                expected_shard_ids=("x", "x"),
            ).validate()
        with self.assertRaises(TideRallyError):
            ShardManifest(
                batch_id="b", farm_id="FARM-1", expected_shard_count=1,
                depends_on_batch_ids=("b",),
            ).validate()

    def test_idempotency_key_cannot_be_rebound_to_another_shard(self) -> None:
        manifest = _manifest(count=2)
        self.gate.submit_shard(manifest, "s1", "shared-key", [1], 1)
        with self.assertRaises(TideRallyError):
            self.gate.submit_shard(manifest, "s2", "shared-key", [2], 1)

    def test_count_based_completion_accepts_any_shard_ids(self) -> None:
        manifest = _manifest(batch_id="loose", count=2)
        r1 = self.gate.submit_shard(manifest, "alpha", "k1", [1], 1)
        self.assertFalse(r1.batch_complete)
        r2 = self.gate.submit_shard(manifest, "beta", "k2", [2], 1)
        self.assertTrue(r2.batch_complete)
        state = self.gate.get_state("FARM-1", "loose")
        self.assertEqual(state.missing_shard_ids, ())
        self.assertTrue(state.is_complete)

    def test_settlement_record_is_idempotent(self) -> None:
        manifest = _manifest(count=1)
        self.gate.submit_shard(manifest, "s1", "k1", [1], 1)
        weights = (0.1, 0.2, 0.3, 0.4)
        first = self.store.record_settlement(
            manifest, lock_rev=2, step_count=1, weights=weights,
            applied_weight=4.0, settlement_idempotency_key="sk",
            shard_commit_log_id=7, committed_ts_ms=123,
        )
        second = self.store.record_settlement(
            manifest, lock_rev=99, step_count=99, weights=weights,
            applied_weight=4.0, settlement_idempotency_key="sk",
            shard_commit_log_id=7, committed_ts_ms=123,
        )
        self.assertEqual(first.lock_rev, second.lock_rev)
        self.assertEqual(second.lock_rev, 2)
        self.assertEqual(len(self.store.list_settlements("FARM-1")), 1)


class TestRallyAdjudication(unittest.TestCase):
    def setUp(self) -> None:
        self.store = TideRallyStore(":memory:", default_farm_id="FARM-1")
        self.gate = TideRallyGateService(self.store)

    def tearDown(self) -> None:
        self.store.close()

    def _fill(self, manifest: ShardManifest, shard_ids: tuple[str, ...]) -> None:
        for idx, sid in enumerate(shard_ids):
            self.gate.submit_shard(manifest, sid, f"k-{manifest.batch_id}-{sid}", [idx], 1)

    def test_missing_shards_park_batch_with_blocker_reason(self) -> None:
        self._fill(_manifest(batch_id="A", count=3, expected_ids=("a", "b", "c")), ("a",))
        sweep = {r.batch_id: r for r in self.gate.adjudicated_sweep("FARM-1")}
        self.assertEqual(sweep["A"].status, BATCH_WAITING)
        self.assertIn("missing:b", sweep["A"].blocked_by_batch_ids)
        self.assertIn("missing:c", sweep["A"].blocked_by_batch_ids)
        self.assertEqual(self.gate.releasable_batches("FARM-1"), [])

    def test_dependency_chain_holds_dependent_batch(self) -> None:
        base = _manifest(batch_id="base", count=1, lane="L", seq=0)
        dependent = _manifest(batch_id="dep", count=1, lane="L", seq=1, deps=("base",))
        self._fill(base, ("x",))
        self._fill(dependent, ("y",))
        sweep = {r.batch_id: r for r in self.gate.adjudicated_sweep("FARM-1")}
        self.assertEqual(sweep["base"].blocked_by_batch_ids, ())
        self.assertTrue(any("dependency:base" in b for b in sweep["dep"].blocked_by_batch_ids))
        releasable = {s.manifest.batch_id for s in self.gate.releasable_batches("FARM-1")}
        self.assertEqual(releasable, {"base"})

    def test_lane_head_of_line_blocks_later_rounds(self) -> None:
        head = _manifest(batch_id="head", count=2, lane="L", seq=0)
        tail = _manifest(batch_id="tail", count=1, lane="L", seq=1)
        self._fill(head, ("h1",))  # incomplete head
        self._fill(tail, ("t1",))  # complete tail, but later in the same lane
        sweep = {r.batch_id: r for r in self.gate.adjudicated_sweep("FARM-1")}
        self.assertTrue(any("lane_head_round:0" in b for b in sweep["tail"].blocked_by_batch_ids))
        self.assertEqual(self.gate.releasable_batches("FARM-1"), [])

    def test_independent_lanes_settle_concurrently(self) -> None:
        alpha = _manifest(batch_id="alpha", count=1, lane="lane-alpha", seq=0)
        beta = _manifest(batch_id="beta", count=1, lane="lane-beta", seq=0)
        blocked = _manifest(batch_id="blocked", count=2, lane="lane-beta", seq=1)
        self._fill(alpha, ("a1",))
        self._fill(beta, ("b1",))
        self._fill(blocked, ("c1",))  # incomplete, later in lane-beta
        releasable = {s.manifest.batch_id for s in self.gate.releasable_batches("FARM-1")}
        self.assertEqual(releasable, {"alpha", "beta"})
        sweep = {r.batch_id: r for r in self.gate.adjudicated_sweep("FARM-1")}
        self.assertTrue(sweep["blocked"].blocked_by_batch_ids)


class TestRallyDurability(unittest.TestCase):
    def test_assembly_state_survives_store_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "rally.sqlite"
            store = TideRallyStore(db_file)
            gate = TideRallyGateService(store)
            manifest = _manifest(count=2)
            gate.submit_shard(manifest, "s1", "k1", [{"v": 1}], 1)
            store.close()

            reopened = TideRallyStore(db_file)
            try:
                gate2 = TideRallyGateService(reopened)
                state = gate2.get_state("FARM-1", "round-A")
                self.assertEqual(state.status, BATCH_WAITING)
                self.assertEqual(state.received_shard_ids, ("s1",))
                retry = gate2.submit_shard(manifest, "s1", "k1", [{"v": 1}], 1)
                self.assertEqual(retry.intake_status, "DUPLICATE")
                self.assertEqual(reopened.count_shard_rows("FARM-1", "round-A"), 1)
            finally:
                reopened.close()


if __name__ == "__main__":
    unittest.main()
