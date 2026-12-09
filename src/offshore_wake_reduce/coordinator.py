"""Runtime coordinator orchestrating SCADA intake, reduction, drift guard, and WAL commits."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

from offshore_wake_reduce.farm_ckpt_wal.contracts import (
    CalibrationRule,
    CheckpointSnapshot,
    OptimisticLockConflictError,
    RetractionReceipt,
    RollbackSnapshot,
    ShardCommitReceipt,
    ShardCommitRequest,
    StaleCalibrationCommitError,
)
from offshore_wake_reduce.farm_ckpt_wal.service import FarmCkptWalStore
from offshore_wake_reduce.gust_drift_guard.contracts import DriftFenceConfig
from offshore_wake_reduce.gust_drift_guard.service import GustDriftGuardService
from offshore_wake_reduce.nacelle_intake.contracts import IntakePolicy, ScadaSlotSample
from offshore_wake_reduce.nacelle_intake.service import NacelleIntakeService
from offshore_wake_reduce.power_parity_probe.contracts import ParityProbeConfig
from offshore_wake_reduce.power_parity_probe.service import PowerParityProbeService
from offshore_wake_reduce.tide_rally_gate import (
    BATCH_WAITING,
    BatchSettlementReceipt,
    ShardIntakeReceipt,
    ShardManifest,
    TideRallyError,
    TideRallyGateService,
    TideRallyStore,
)
from offshore_wake_reduce.turbine_shard_sum.service import TurbineShardReducer
from offshore_wake_reduce.wake_mask_norm.contracts import WakeScaleConfig
from offshore_wake_reduce.wake_mask_norm.service import WakeMaskNormalizer
from offshore_wake_reduce.yaw_accum_step.contracts import YawAccumConfig
from offshore_wake_reduce.yaw_accum_step.service import YawAccumService


def load_defaults_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Load runtime defaults from JSON or return embedded standard-library defaults."""
    fallback: Dict[str, Any] = {
        "farm_id": "NORTH-ARRAY-04", "calib_version": "cal-v1.0.0", "micro_batch_size": 4,
        "max_shard_slots": 64, "sentinel_power_kw": -9999.0, "min_variance_floor": 1e-9,
        "learning_rate": 0.025, "grad_clip_norm": 4.0, "yaw_decay": 0.001,
        "gust_z_threshold": 3.5, "gust_min_weight": 0.15, "softmax_temp": 1.25, "parity_abs_tol": 1e-11,
    }
    if config_path is None:
        default_file = Path(__file__).resolve().parents[2] / "config" / "defaults.json"
        if default_file.is_file():
            config_path = default_file
    if config_path is not None and Path(config_path).is_file():
        fallback.update(json.loads(Path(config_path).read_text(encoding="utf-8")))
    return fallback


def build_synthetic_scada_stream(
    count: int = 16, calib_version: str = "cal-v1.0.0",
    base_ts_ms: int = 1_700_000_000_000, include_anomalies: bool = True,
) -> List[ScadaSlotSample]:
    """Generate deterministic offshore turbine SCADA telemetry with optional masked slots."""
    samples: List[ScadaSlotSample] = []
    for idx in range(count):
        slot_active = not (include_anomalies and idx == count - 2 and count >= 4)
        is_padding = bool(include_anomalies and idx == count - 1 and count >= 4)
        samples.append(
            ScadaSlotSample(
                turbine_id=f"WTG-{(idx % 6) + 1:02d}", shard_id=f"shard-{(idx % 3) + 1:02d}",
                slot_index=idx, timestamp_ms=base_ts_ms + idx * 1000,
                wind_speed_mps=9.2 + (idx % 5) * 1.15,
                active_power_kw=1850.0 + (idx % 5) * 320.0 + (idx % 3) * 45.0,
                turbulence_intensity=0.09 + (idx % 4) * 0.025,
                yaw_error_deg=((idx % 7) - 3) * 1.4,
                slot_active=slot_active, is_padding=is_padding, calib_version=calib_version,
            )
        )
    return samples


def sample_to_dict(sample: ScadaSlotSample) -> Dict[str, Any]:
    """Serialize a SCADA sample into a JSON-stable plain dict for durable shard storage."""
    return {
        "turbine_id": sample.turbine_id,
        "shard_id": sample.shard_id,
        "slot_index": sample.slot_index,
        "timestamp_ms": sample.timestamp_ms,
        "wind_speed_mps": sample.wind_speed_mps,
        "active_power_kw": sample.active_power_kw,
        "turbulence_intensity": sample.turbulence_intensity,
        "yaw_error_deg": sample.yaw_error_deg,
        "slot_active": sample.slot_active,
        "is_padding": sample.is_padding,
        "calib_version": sample.calib_version,
        "slot_weight": sample.slot_weight,
    }


def sample_from_dict(item: Dict[str, Any]) -> ScadaSlotSample:
    """Rebuild a SCADA sample from its durable plain-dict representation."""
    return ScadaSlotSample(
        turbine_id=str(item["turbine_id"]),
        shard_id=str(item["shard_id"]),
        slot_index=int(item["slot_index"]),
        timestamp_ms=int(item["timestamp_ms"]),
        wind_speed_mps=float(item["wind_speed_mps"]),
        active_power_kw=float(item["active_power_kw"]),
        turbulence_intensity=float(item["turbulence_intensity"]),
        yaw_error_deg=float(item["yaw_error_deg"]),
        slot_active=bool(item["slot_active"]),
        is_padding=bool(item["is_padding"]),
        calib_version=str(item["calib_version"]),
        slot_weight=float(item["slot_weight"]),
    )


class FarmCoordinator:
    """Coordinates all offshore wake reduction modules and WAL persistence."""

    def __init__(self, db_path: str | Path = ":memory:", config_path: str | Path | None = None) -> None:
        self.cfg = load_defaults_config(config_path)
        self.farm_id = str(self.cfg["farm_id"])
        self.store = FarmCkptWalStore(db_path=db_path, default_farm_id=self.farm_id)
        # The rally barrier shares the durable SQLite file (separate connection,
        # separate transactions) so assembly state survives process restarts.
        self.rally_store = TideRallyStore(db_path=db_path, default_farm_id=self.farm_id)
        self.gate = TideRallyGateService(self.rally_store)
        # Serializes barrier sweeps so concurrent shard submissions cannot interleave
        # settlements against the same farm checkpoint.
        self._rally_lock = threading.RLock()
        snap = self.store.ensure_initialized(
            farm_id=self.farm_id, calib_version=str(self.cfg["calib_version"]),
            learning_rate=float(self.cfg["learning_rate"]),
        )
        rule = self.store.get_active_calibration(self.farm_id)
        self.intake = NacelleIntakeService(IntakePolicy(
            farm_id=self.farm_id, calib_version=rule.calib_version,
            micro_batch_size=int(self.cfg["micro_batch_size"]), sentinel_power_kw=float(self.cfg["sentinel_power_kw"]),
        ))
        self.normalizer = WakeMaskNormalizer(WakeScaleConfig(
            calib_version=rule.calib_version, scale_factor=rule.scale_factor, offset_kw=rule.offset_kw,
            min_variance_floor=float(self.cfg["min_variance_floor"]), softmax_temp=float(self.cfg["softmax_temp"]),
        ))
        self.reducer = TurbineShardReducer(calib_version=rule.calib_version)
        self.yaw_svc = YawAccumService(YawAccumConfig(
            calib_version=rule.calib_version, learning_rate=rule.learning_rate,
            grad_clip_norm=float(self.cfg["grad_clip_norm"]), yaw_decay=float(self.cfg["yaw_decay"]),
            epoch_id=snap.epoch_id,
        ))
        self.guard = GustDriftGuardService(DriftFenceConfig(
            active_calib_version=rule.calib_version, active_epoch_id=snap.epoch_id,
            gust_z_threshold=float(self.cfg["gust_z_threshold"]), gust_min_weight=float(self.cfg["gust_min_weight"]),
        ))
        self.probe = PowerParityProbeService(ParityProbeConfig(
            calib_version=rule.calib_version, micro_batch_size=int(self.cfg["micro_batch_size"]),
            abs_tol=float(self.cfg["parity_abs_tol"]),
        ))

    def close(self) -> None:
        self.rally_store.close()
        self.store.close()

    def _propagate_calibration(self, rule: CalibrationRule, epoch_id: int) -> None:
        self.intake.update_calib_version(rule.calib_version)
        self.normalizer.apply_calibration(WakeScaleConfig(
            calib_version=rule.calib_version, scale_factor=rule.scale_factor, offset_kw=rule.offset_kw,
            min_variance_floor=self.normalizer.config.min_variance_floor, softmax_temp=self.normalizer.config.softmax_temp,
        ))
        self.reducer.set_calib_version(rule.calib_version)
        self.yaw_svc.sync_calibration(rule.calib_version, epoch_id=epoch_id)
        self.guard.sync_fence(rule.calib_version, epoch_id=epoch_id)
        self.probe = PowerParityProbeService(ParityProbeConfig(
            calib_version=rule.calib_version, micro_batch_size=self.probe.config.micro_batch_size,
            abs_tol=self.probe.config.abs_tol,
        ))

    def current_status(self) -> Dict[str, Any]:
        snap = self.store.load_checkpoint(self.farm_id)
        rule = self.store.get_active_calibration(self.farm_id)
        return {
            "farm_id": self.farm_id, "calib_version": rule.calib_version, "epoch_id": snap.epoch_id,
            "lock_rev": snap.lock_rev, "step_count": snap.step_count, "weights": list(snap.weights),
            "journal_mode": self.store.journal_mode(),
        }

    def promote_calibration(
        self, calib_version: str, scale_factor: float = 1.0, offset_kw: float = 0.0, learning_rate: float = 0.025,
    ) -> CheckpointSnapshot:
        rule = self.store.register_calibration(
            CalibrationRule(self.farm_id, calib_version, scale_factor, offset_kw, learning_rate, True), activate=True
        )
        snap = self.store.load_checkpoint(self.farm_id)
        self._propagate_calibration(rule, snap.epoch_id)
        return snap

    def rollback_calibration(self, target_calib_version: str, expected_lock_rev: int) -> RollbackSnapshot:
        rb = self.store.rollback_calibration(self.farm_id, target_calib_version, expected_lock_rev)
        self.yaw_svc.isolate_rollback_state(
            rb.checkpoint.weights, rb.checkpoint.step_count, rb.restored_rule.calib_version, rb.checkpoint.epoch_id
        )
        self._propagate_calibration(rb.restored_rule, rb.checkpoint.epoch_id)
        return rb

    def retract_shard(self, idempotency_key: str, expected_lock_rev: int) -> RetractionReceipt:
        return self.store.retract_shard(self.farm_id, idempotency_key, expected_lock_rev)

    def _compute_pipeline(
        self,
        samples: Sequence[ScadaSlotSample],
        shard_id: str,
        cutoff_ts_ms: int | None,
        snap: CheckpointSnapshot,
    ) -> Dict[str, Any]:
        """Run intake -> normalize -> reduce -> guard -> yaw against a fixed checkpoint snapshot.

        Pure computation: no ledger mutation. Both the single-shard commit path and the
        assembled whole-batch rally path call this, which is what makes their weights and
        reconciliation records identical for the same set of telemetry.
        """
        slices, intake_report = self.intake.ingest_and_slice(samples, cutoff_ts_ms=cutoff_ts_ms)
        buckets = [self.normalizer.accumulate_bucket(sl.records) for sl in slices]
        global_stats = self.normalizer.resolve_stats(self.normalizer.merge_buckets(buckets))

        shard_vecs = [
            self.reducer.reduce_frame(
                self.normalizer.normalize_frame(sl.records, frame_id=f"{shard_id}-{idx}", external_stats=global_stats),
                shard_id=f"{shard_id}-{idx}",
            )
            for idx, sl in enumerate(slices)
        ]
        guard_report = self.guard.evaluate_batch(shard_vecs, global_stats)
        accepted_vecs = [v for v in shard_vecs if v.shard_id not in guard_report.rejected_shards]
        state = snap.to_yaw_state()
        grad_buf = self.yaw_svc.accumulate_many(accepted_vecs, state, shard_scales=guard_report.shard_scales)
        next_state, step_receipt = self.yaw_svc.apply_step(state, grad_buf)
        return {
            "intake": asdict(intake_report),
            "stats": asdict(global_stats),
            "rejected_shards": list(guard_report.rejected_shards),
            "outlier_shards": list(guard_report.outlier_shards),
            "step": asdict(step_receipt),
            "next_state": next_state,
            "step_receipt": step_receipt,
        }

    def process_and_commit(
        self, samples: Sequence[ScadaSlotSample], idempotency_key: str,
        shard_id: str = "batch-shard", expected_lock_rev: int | None = None, cutoff_ts_ms: int | None = None,
    ) -> Dict[str, Any]:
        """Execute full intake -> normalize -> reduce -> guard -> yaw -> WAL commit pipeline."""
        snap = self.store.load_checkpoint(self.farm_id)
        rev = snap.lock_rev if expected_lock_rev is None else expected_lock_rev
        computed = self._compute_pipeline(samples, shard_id, cutoff_ts_ms, snap)
        next_state = computed["next_state"]
        step_receipt = computed["step_receipt"]
        state = snap.to_yaw_state()
        dw = tuple(nw - ow for nw, ow in zip(next_state.weights, state.weights))
        commit_receipt: ShardCommitReceipt = self.store.commit_shard_step(ShardCommitRequest(
            farm_id=self.farm_id, idempotency_key=idempotency_key, shard_id=shard_id,
            calib_version=snap.calib_version, epoch_id=snap.epoch_id, expected_lock_rev=rev,
            next_state=next_state, delta_weights=(dw[0], dw[1], dw[2], dw[3]),
            applied_weight=step_receipt.applied_weight, committed_ts_ms=int(time.time() * 1000),
        ))
        return {
            "intake": computed["intake"], "stats": computed["stats"],
            "rejected_shards": computed["rejected_shards"],
            "outlier_shards": computed["outlier_shards"],
            "step": computed["step"], "commit": asdict(commit_receipt),
        }

    # ------------------------------------------------------------- tide rally gate
    @staticmethod
    def rally_settlement_key(farm_id: str, batch_id: str) -> str:
        """Deterministic WAL idempotency key for a whole-batch rally settlement."""
        return f"rally-settle:{farm_id}:{batch_id}"

    def submit_rally_shard(
        self,
        manifest: ShardManifest,
        shard_id: str,
        idempotency_key: str,
        samples: Sequence[ScadaSlotSample],
    ) -> Dict[str, Any]:
        """Durably accept one shard of a reporting round and settle its round if complete.

        The batch ledger is never touched while shards are still outstanding. When the
        final shard arrives and the round has no dependency blocker, the whole assembled
        telemetry set is reduced exactly like a full-batch submission and one settlement
        record is written. Cross-batch lane ordering is adjudicated by
        :meth:`settle_rally_batches` (the explicit sweep), which is also the restart path.
        """
        if manifest.farm_id != self.farm_id:
            raise TideRallyError(
                f"manifest farm {manifest.farm_id} does not match coordinator farm {self.farm_id}"
            )
        payload = [sample_to_dict(s) for s in samples]
        with self._rally_lock:
            receipt: ShardIntakeReceipt = self.gate.submit_shard(
                manifest=manifest,
                shard_id=shard_id,
                idempotency_key=idempotency_key,
                payload=payload,
                sample_count=len(payload),
            )
            settlement: BatchSettlementReceipt | None = None
            if receipt.batch_complete:
                # Adjudicate only this round: hard fence/lock error surfaces here.
                verdict = self.gate.adjudicate_batch(self.farm_id, manifest.batch_id)
                if not verdict.blocked_by_batch_ids:
                    settlement = self._settle_one_batch(manifest.batch_id)
        return {
            "intake": asdict(receipt),
            "settlement": asdict(settlement) if settlement is not None else None,
        }

    def settle_rally_batches(self) -> List[BatchSettlementReceipt]:
        """Adjudicate every open batch and settle all releasable, complete rounds.

        Safe to call repeatedly, including after a process restart: settled batches are
        echoed from durable storage instead of being re-reduced or re-appended. A batch
        blocked by a stale calibration fence is held in WAITING with a blocker reason so
        it never starves unrelated batches in other lanes.
        """
        results: List[BatchSettlementReceipt] = []
        with self._rally_lock:
            adjudicated = self.gate.adjudicated_sweep(self.farm_id)
            for verdict in adjudicated:
                prior = self.rally_store.get_settlement(self.farm_id, verdict.batch_id)
                if prior is not None:
                    results.append(prior)
                    continue
                if verdict.blocked_by_batch_ids or not self.gate.get_state(
                    self.farm_id, verdict.batch_id
                ).is_complete:
                    results.append(verdict)
                    continue
                try:
                    results.append(self._settle_one_batch(verdict.batch_id))
                except StaleCalibrationCommitError as exc:
                    state = self.gate.get_state(self.farm_id, verdict.batch_id)
                    results.append(BatchSettlementReceipt(
                        farm_id=self.farm_id,
                        batch_id=verdict.batch_id,
                        settle_lane=verdict.settle_lane,
                        round_seq=verdict.round_seq,
                        status=BATCH_WAITING,
                        received_shard_ids=state.received_shard_ids,
                        missing_shard_ids=(),
                        blocked_by_batch_ids=(f"stale_calibration_fence:{exc}",),
                    ))
        return results

    def _settle_one_batch(self, batch_id: str) -> BatchSettlementReceipt:
        """Reduce one fully assembled batch as a whole and append exactly one ledger row."""
        state = self.gate.require_complete(self.farm_id, batch_id)
        manifest = state.manifest
        settlement_key = self.rally_settlement_key(self.farm_id, batch_id)

        # Idempotency guard: a crash between the WAL commit and the settlement insert
        # must not create a second ledger row when the sweep retries.
        prior = self.rally_store.get_settlement(self.farm_id, batch_id)
        if prior is not None:
            return prior

        stored = self.rally_store.load_shard_payloads(self.farm_id, batch_id)
        assembled: List[ScadaSlotSample] = []
        for _shard_id, _idem, payload in stored:
            assembled.extend(sample_from_dict(item) for item in payload)

        snap = self.store.load_checkpoint(self.farm_id)
        # Fence before any reduction: a calibration promoted while the round was open
        # must leave the batch WAITING (durable assembly retained), never half-settled.
        sample_versions = {s.calib_version for s in assembled}
        stale_versions = sample_versions - {snap.calib_version}
        if stale_versions:
            raise StaleCalibrationCommitError(
                f"rally batch {batch_id} carries stale calibration versions {sorted(stale_versions)}; "
                f"active version is {snap.calib_version}"
            )
        computed = self._compute_pipeline(
            assembled, shard_id=f"rally-{batch_id}",
            cutoff_ts_ms=manifest.cutoff_ts_ms, snap=snap,
        )
        next_state = computed["next_state"]
        step_receipt = computed["step_receipt"]
        yaw_state = snap.to_yaw_state()
        dw = tuple(nw - ow for nw, ow in zip(next_state.weights, yaw_state.weights))
        committed_ts_ms = int(time.time() * 1000)
        commit_receipt: ShardCommitReceipt = self.store.commit_shard_step(ShardCommitRequest(
            farm_id=self.farm_id, idempotency_key=settlement_key, shard_id=f"rally-{batch_id}",
            calib_version=snap.calib_version, epoch_id=snap.epoch_id,
            expected_lock_rev=snap.lock_rev,
            next_state=next_state, delta_weights=(dw[0], dw[1], dw[2], dw[3]),
            applied_weight=step_receipt.applied_weight, committed_ts_ms=committed_ts_ms,
        ))
        return self.rally_store.record_settlement(
            manifest=manifest,
            lock_rev=commit_receipt.lock_rev,
            step_count=commit_receipt.step_count,
            weights=commit_receipt.weights,
            applied_weight=step_receipt.applied_weight,
            settlement_idempotency_key=settlement_key,
            shard_commit_log_id=self.store.get_commit_log_row_id(self.farm_id, settlement_key),
            committed_ts_ms=committed_ts_ms,
        )

    def rally_status(self, batch_id: str) -> Dict[str, Any]:
        """Return assembly + settlement view for one reporting round."""
        assembly = self.gate.get_state(self.farm_id, batch_id)
        settlement = self.rally_store.get_settlement(self.farm_id, batch_id)
        return {
            "assembly": asdict(assembly),
            "settlement": asdict(settlement) if settlement is not None else None,
        }

    def run_demo_cycle(self) -> Dict[str, Any]:
        samples = build_synthetic_scada_stream(count=16, calib_version=self.intake.policy.calib_version)
        commit_out = self.process_and_commit(samples, idempotency_key="demo-shard-01", shard_id="demo-01")
        parity = self.probe.verify_parity(samples)
        return {
            "status": self.current_status(), "pipeline": commit_out,
            "parity": {
                "passed": parity.passed, "max_power_diff": parity.max_power_diff,
                "max_weight_diff": parity.max_weight_diff, "padding_zero_verified": parity.padding_zero_verified,
            },
        }

    def run_bench(self, items: int = 400) -> Dict[str, Any]:
        small_n = max(50, items // 8)
        large_n = max(small_n + 50, items)
        mem = self.probe.probe_linear_memory(small_n=small_n, large_n=large_n)
        samples = build_synthetic_scada_stream(count=min(items, 128), calib_version=self.intake.policy.calib_version)
        t0 = time.perf_counter()
        parity = self.probe.verify_parity(samples)
        return {
            "items": items, "memory_probe": asdict(mem),
            "parity_passed": parity.passed, "parity_elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def run_fault_replay(self) -> Dict[str, Any]:
        """Replay optimistic lock conflict, idempotency, shard retraction, and rollback."""
        snap0 = self.store.load_checkpoint(self.farm_id)
        samples = build_synthetic_scada_stream(count=12, calib_version=snap0.calib_version)
        first = self.process_and_commit(samples, idempotency_key="fault-key-1", shard_id="fault-s1")
        replay = self.process_and_commit(samples, idempotency_key="fault-key-1", shard_id="fault-s1")
        lock_conflict_caught = False
        try:
            self.process_and_commit(samples, "fault-key-conflict", "fault-s2", expected_lock_rev=snap0.lock_rev)
        except OptimisticLockConflictError:
            lock_conflict_caught = True
        retract = self.retract_shard("fault-key-1", expected_lock_rev=first["commit"]["lock_rev"])
        promoted = self.promote_calibration("cal-v2.0.0", scale_factor=1.05, offset_kw=12.0)
        rolled = self.rollback_calibration("cal-v1.0.0", expected_lock_rev=promoted.lock_rev)
        return {
            "idempotent_replay_deduplicated": bool(replay["commit"]["deduplicated"]),
            "optimistic_lock_conflict_caught": lock_conflict_caught,
            "retracted_shard_id": retract.shard_id, "promoted_version": promoted.calib_version,
            "rolled_back_version": rolled.restored_rule.calib_version,
            "invalidated_commits": rolled.invalidated_commits, "final_status": self.current_status(),
        }

    def run_rally_replay(self, shard_count: int = 4, items_per_shard: int = 6) -> Dict[str, Any]:
        """Exercise out-of-order shard assembly, restart retries, and lane adjudication."""
        calib = self.intake.policy.calib_version
        total = shard_count * items_per_shard
        all_samples = build_synthetic_scada_stream(count=total, calib_version=calib)
        partitions: Dict[str, List[ScadaSlotSample]] = {
            f"rally-shard-{idx:02d}": [] for idx in range(shard_count)
        }
        for sample in all_samples:
            partitions[f"rally-shard-{sample.slot_index % shard_count:02d}"].append(sample)

        manifest = ShardManifest(
            batch_id="rally-round-A", farm_id=self.farm_id, expected_shard_count=shard_count,
            round_seq=0, settle_lane="lane-alpha",
        )
        shard_ids = list(partitions)
        # Submit every shard except the last one, deliberately out of order.
        before_rows = self.rally_store.count_shard_rows(self.farm_id)
        for shard_id in reversed(shard_ids[:-1]):
            out = self.submit_rally_shard(
                manifest, shard_id=shard_id,
                idempotency_key=f"rally-A:{shard_id}", samples=partitions[shard_id],
            )
            if out["settlement"] is not None:
                raise TideRallyError("partial batch must not settle before all shards arrive")
        waiting = self.gate.get_state(self.farm_id, "rally-round-A")
        held_out_of_ledger = waiting.status == "WAITING" and not waiting.is_complete

        # Retry an already received shard: no new durable shard row may appear.
        retry_out = self.submit_rally_shard(
            manifest, shard_id=shard_ids[0],
            idempotency_key=f"rally-A:{shard_ids[0]}", samples=partitions[shard_ids[0]],
        )
        retry_deduped = retry_out["intake"]["intake_status"] == "DUPLICATE"
        rows_after_retry = self.rally_store.count_shard_rows(self.farm_id)
        retry_no_new_row = rows_after_retry == before_rows + (shard_count - 1)

        # Final shard arrives -> whole-batch settlement, exactly one ledger row.
        self.submit_rally_shard(
            manifest, shard_id=shard_ids[-1],
            idempotency_key=f"rally-A:{shard_ids[-1]}", samples=partitions[shard_ids[-1]],
        )
        settlement = self.rally_store.get_settlement(self.farm_id, "rally-round-A")
        settled_once = settlement is not None
        sweep_again = self.settle_rally_batches()
        no_double_settle = sum(
            1 for item in sweep_again if item.batch_id == "rally-round-A" and item.lock_rev is not None
        ) == 1

        # Whole-batch reference over identical telemetry, run from the same starting
        # checkpoint state the rally round settled from (a fresh coordinator).
        reference_coord = FarmCoordinator(":memory:")
        try:
            reference = reference_coord.process_and_commit(
                all_samples, idempotency_key="rally-A-whole-batch-reference", shard_id="rally-ref"
            )
        finally:
            reference_coord.close()
        weight_diffs = [
            abs(a - b) for a, b in zip(reference["commit"]["weights"], settlement.weights)
        ] if (settled_once and settlement.weights is not None) else [float("inf")]

        # Independent batch in another lane settles even though a blocked lane-B round waits.
        independent = ShardManifest(
            batch_id="rally-round-B", farm_id=self.farm_id, expected_shard_count=1,
            round_seq=0, settle_lane="lane-beta",
        )
        self.submit_rally_shard(
            independent, shard_id="solo-01", idempotency_key="rally-B:solo",
            samples=all_samples[:items_per_shard],
        )
        blocked = ShardManifest(
            batch_id="rally-round-C", farm_id=self.farm_id, expected_shard_count=2,
            round_seq=1, settle_lane="lane-beta",
            depends_on_batch_ids=("rally-round-missing",),
        )
        self.submit_rally_shard(
            blocked, shard_id="c-01", idempotency_key="rally-C:c-01",
            samples=all_samples[:items_per_shard],
        )
        sweep = self.settle_rally_batches()
        verdicts = {item.batch_id: item for item in sweep}
        independent_settled = verdicts["rally-round-B"].lock_rev is not None
        blocked_waits = bool(verdicts["rally-round-C"].blocked_by_batch_ids)

        return {
            "held_out_of_ledger_until_complete": held_out_of_ledger,
            "retry_deduplicated": retry_deduped,
            "retry_created_no_new_shard_row": retry_no_new_row,
            "settled_exactly_once": settled_once and no_double_settle,
            "max_vs_whole_batch_weight_diff": max(weight_diffs),
            "independent_batch_settled": independent_settled,
            "blocked_batch_held": blocked_waits,
            "final_status": self.current_status(),
        }

    def run_rally_budget_bench(self, items: int = 400, shard_count: int = 8) -> Dict[str, Any]:
        """Compare shard-rally vs whole-batch time and tracemalloc peak (budget: 3x)."""
        import tracemalloc

        calib = self.intake.policy.calib_version
        all_samples = build_synthetic_scada_stream(count=items, calib_version=calib)
        partitions: List[List[ScadaSlotSample]] = [[] for _ in range(shard_count)]
        for sample in all_samples:
            partitions[sample.slot_index % shard_count].append(sample)

        # Whole-batch baseline (separate coordinator so checkpoint state is identical).
        baseline_coord = FarmCoordinator(":memory:", config_path=None)
        try:
            tracemalloc.start()
            t0 = time.perf_counter()
            baseline_coord.process_and_commit(
                all_samples, idempotency_key="baseline-whole", shard_id="baseline"
            )
            base_elapsed_ms = (time.perf_counter() - t0) * 1000.0
            _, base_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        finally:
            baseline_coord.close()

        tracemalloc.start()
        t0 = time.perf_counter()
        manifest = ShardManifest(
            batch_id="budget-round", farm_id=self.farm_id, expected_shard_count=shard_count,
            round_seq=0, settle_lane="budget-lane",
        )
        for idx, part in enumerate(partitions):
            self.submit_rally_shard(
                manifest, shard_id=f"budget-shard-{idx:02d}",
                idempotency_key=f"budget:{idx:02d}", samples=part,
            )
        rally_elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, rally_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        settlement = self.rally_store.get_settlement(self.farm_id, "budget-round")
        time_ratio = rally_elapsed_ms / max(base_elapsed_ms, 1e-9)
        peak_ratio = rally_peak / max(base_peak, 1)
        return {
            "items": items,
            "shard_count": shard_count,
            "baseline_elapsed_ms": round(base_elapsed_ms, 3),
            "rally_elapsed_ms": round(rally_elapsed_ms, 3),
            "elapsed_ratio": round(time_ratio, 3),
            "baseline_peak_bytes": base_peak,
            "rally_peak_bytes": rally_peak,
            "peak_memory_ratio": round(peak_ratio, 3),
            "budget_limit": 3.0,
            "within_budget": time_ratio <= 3.0 and peak_ratio <= 3.0,
            "settlement_lock_rev": settlement.lock_rev if settlement else None,
        }
