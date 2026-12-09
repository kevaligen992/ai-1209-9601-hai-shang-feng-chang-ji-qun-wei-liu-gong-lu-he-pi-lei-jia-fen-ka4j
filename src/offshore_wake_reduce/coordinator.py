"""Runtime coordinator orchestrating SCADA intake, reduction, drift guard, and WAL commits."""

from __future__ import annotations

import json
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
)
from offshore_wake_reduce.farm_ckpt_wal.service import FarmCkptWalStore
from offshore_wake_reduce.gust_drift_guard.contracts import DriftFenceConfig
from offshore_wake_reduce.gust_drift_guard.service import GustDriftGuardService
from offshore_wake_reduce.nacelle_intake.contracts import IntakePolicy, ScadaSlotSample
from offshore_wake_reduce.nacelle_intake.service import NacelleIntakeService
from offshore_wake_reduce.power_parity_probe.contracts import ParityProbeConfig
from offshore_wake_reduce.power_parity_probe.service import PowerParityProbeService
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


class FarmCoordinator:
    """Coordinates all seven offshore wake reduction modules and WAL persistence."""

    def __init__(self, db_path: str | Path = ":memory:", config_path: str | Path | None = None) -> None:
        self.cfg = load_defaults_config(config_path)
        self.farm_id = str(self.cfg["farm_id"])
        self.store = FarmCkptWalStore(db_path=db_path, default_farm_id=self.farm_id)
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

    def process_and_commit(
        self, samples: Sequence[ScadaSlotSample], idempotency_key: str,
        shard_id: str = "batch-shard", expected_lock_rev: int | None = None, cutoff_ts_ms: int | None = None,
    ) -> Dict[str, Any]:
        """Execute full intake -> normalize -> reduce -> guard -> yaw -> WAL commit pipeline."""
        snap = self.store.load_checkpoint(self.farm_id)
        rev = snap.lock_rev if expected_lock_rev is None else expected_lock_rev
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
        dw = tuple(nw - ow for nw, ow in zip(next_state.weights, state.weights))
        commit_receipt: ShardCommitReceipt = self.store.commit_shard_step(ShardCommitRequest(
            farm_id=self.farm_id, idempotency_key=idempotency_key, shard_id=shard_id,
            calib_version=snap.calib_version, epoch_id=snap.epoch_id, expected_lock_rev=rev,
            next_state=next_state, delta_weights=(dw[0], dw[1], dw[2], dw[3]),
            applied_weight=step_receipt.applied_weight, committed_ts_ms=int(time.time() * 1000),
        ))
        return {
            "intake": asdict(intake_report), "stats": asdict(global_stats),
            "rejected_shards": list(guard_report.rejected_shards),
            "outlier_shards": list(guard_report.outlier_shards),
            "step": asdict(step_receipt), "commit": asdict(commit_receipt),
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
