"""Batch-barrier adjudication over the durable rally store.

The gate decides, purely from persisted assembly state, which reporting rounds are
allowed to settle:

* an incomplete batch (missing shards) is held in WAITING;
* a batch whose declared dependencies have not all settled is held in WAITING;
* within a settlement lane batches settle strictly in ``round_seq`` order, so a
  blocked round also parks every later round in the same lane;
* complete, unblocked batches in independent lanes (or the head of their lane)
  are released for whole-batch settlement.

No checkpoint mutation happens here — the gate only adjudicates; the coordinator
runs the deterministic reduction pipeline and records the settlement result.
"""

from __future__ import annotations

from typing import Dict, List

from .contracts import (
    BATCH_SETTLED,
    BATCH_WAITING,
    BatchAssemblyState,
    BatchSettlementReceipt,
    ShardIntakeReceipt,
    ShardManifest,
    TideRallyError,
)
from .service import TideRallyStore


class TideRallyGateService:
    """Stateful adjudication facade over :class:`TideRallyStore`."""

    def __init__(self, store: TideRallyStore) -> None:
        self.store = store

    def submit_shard(
        self,
        manifest: ShardManifest,
        shard_id: str,
        idempotency_key: str,
        payload: object,
        sample_count: int,
    ) -> ShardIntakeReceipt:
        """Register the round and durably accept (or dedupe) one shard."""
        manifest.validate()
        self.store.register_batch(manifest)
        return self.store.accept_shard(manifest, shard_id, idempotency_key, payload, sample_count)

    def get_state(self, farm_id: str, batch_id: str) -> BatchAssemblyState:
        return self.store.get_batch_state(farm_id, batch_id)

    def list_states(self, farm_id: str) -> List[BatchAssemblyState]:
        return self.store.list_batch_states(farm_id)

    def get_settlement(self, farm_id: str, batch_id: str) -> BatchSettlementReceipt | None:
        return self.store.get_settlement(farm_id, batch_id)

    def adjudicated_sweep(self, farm_id: str) -> List[BatchSettlementReceipt]:
        """Return receipts for every batch, marking WAITING batches with their blockers.

        Already-settled batches are echoed back from the settlement log so callers can
        retry the sweep after a crash without re-settling anything.
        """
        states = self.store.list_batch_states(farm_id)
        settled_ids = {s.manifest.batch_id for s in states if s.status == BATCH_SETTLED}
        receipts: List[BatchSettlementReceipt] = []

        # Per-lane head of line: the smallest round_seq still WAITING in each lane.
        lane_min_waiting: Dict[str, int] = {}
        for state in states:
            if state.status == BATCH_WAITING:
                lane = state.manifest.effective_lane()
                prev = lane_min_waiting.get(lane)
                if prev is None or state.manifest.round_seq < prev:
                    lane_min_waiting[lane] = state.manifest.round_seq

        for state in states:
            manifest = state.manifest
            batch_id = manifest.batch_id
            if state.status == BATCH_SETTLED:
                settled = self.store.get_settlement(farm_id, batch_id)
                if settled is not None:
                    receipts.append(settled)
                continue

            blockers: List[str] = []
            if not state.is_complete:
                blockers.extend(f"missing:{sid}" for sid in state.missing_shard_ids)
                if not state.missing_shard_ids:
                    blockers.append(
                        f"missing:{manifest.expected_shard_count - len(state.received_shard_ids)}_unidentified_shards"
                    )
            for dep in manifest.depends_on_batch_ids:
                if dep not in settled_ids:
                    blockers.append(f"dependency:{dep}")

            lane = manifest.effective_lane()
            lane_head = lane_min_waiting.get(lane)
            if lane_head is not None and manifest.round_seq > lane_head:
                blockers.append(f"lane_head_round:{lane_head}")

            receipts.append(
                BatchSettlementReceipt(
                    farm_id=farm_id,
                    batch_id=batch_id,
                    settle_lane=lane,
                    round_seq=manifest.round_seq,
                    status=BATCH_WAITING if blockers else BATCH_SETTLED,
                    received_shard_ids=state.received_shard_ids,
                    missing_shard_ids=state.missing_shard_ids,
                    blocked_by_batch_ids=tuple(blockers),
                )
            )
        return receipts

    def adjudicate_batch(self, farm_id: str, batch_id: str) -> BatchSettlementReceipt:
        """Adjudicate a single batch from its own durable state.

        Completeness and dependency satisfaction are read directly; lane head-of-line
        ordering is enforced by the coordinator's per-farm sweep lock instead of a
        table scan, keeping this call O(shards of this batch).
        """
        state = self.store.get_batch_state(farm_id, batch_id)
        manifest = state.manifest
        if state.status == BATCH_SETTLED:
            settled = self.store.get_settlement(farm_id, batch_id)
            if settled is not None:
                return settled

        blockers: List[str] = []
        if not state.is_complete:
            blockers.extend(f"missing:{sid}" for sid in state.missing_shard_ids)
            if not state.missing_shard_ids:
                blockers.append(
                    f"missing:{manifest.expected_shard_count - len(state.received_shard_ids)}_unidentified_shards"
                )
        for dep in manifest.depends_on_batch_ids:
            try:
                dep_state = self.store.get_batch_state(farm_id, dep)
            except TideRallyError:
                dep_state = None
            if dep_state is None or dep_state.status != BATCH_SETTLED:
                blockers.append(f"dependency:{dep}")

        return BatchSettlementReceipt(
            farm_id=farm_id,
            batch_id=batch_id,
            settle_lane=manifest.effective_lane(),
            round_seq=manifest.round_seq,
            status=BATCH_WAITING if blockers else BATCH_SETTLED,
            received_shard_ids=state.received_shard_ids,
            missing_shard_ids=state.missing_shard_ids,
            blocked_by_batch_ids=tuple(blockers),
        )

    def releasable_batches(self, farm_id: str) -> List[BatchAssemblyState]:
        """Complete, unblocked batches eligible for whole-batch settlement right now."""
        releasable: List[BatchAssemblyState] = []
        for receipt in self.adjudicated_sweep(farm_id):
            # A receipt carrying lock_rev is an already-persisted settlement, not a release.
            if receipt.lock_rev is not None:
                continue
            state = self.store.get_batch_state(farm_id, receipt.batch_id)
            if state.status == BATCH_WAITING and not receipt.blocked_by_batch_ids and state.is_complete:
                releasable.append(state)
        return releasable

    def require_complete(self, farm_id: str, batch_id: str) -> BatchAssemblyState:
        """Raise unless the batch is fully assembled and still open."""
        state = self.store.get_batch_state(farm_id, batch_id)
        if state.status == BATCH_SETTLED:
            raise TideRallyError(f"batch {batch_id} already settled")
        if not state.is_complete:
            raise TideRallyError(
                f"batch {batch_id} incomplete: {len(state.received_shard_ids)}/"
                f"{state.manifest.expected_shard_count} shards received"
            )
        return state
