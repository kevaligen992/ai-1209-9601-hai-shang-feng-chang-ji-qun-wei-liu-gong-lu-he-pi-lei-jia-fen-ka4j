"""SQLite WAL checkpoint store with BEGIN IMMEDIATE optimistic concurrency."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Tuple

from .contracts import (
    CalibrationRule,
    CheckpointSnapshot,
    CheckpointWalError,
    OptimisticLockConflictError,
    RetractionReceipt,
    RollbackSnapshot,
    ShardCommitReceipt,
    ShardCommitRequest,
    StaleCalibrationCommitError,
)


def _now_ms() -> int:
    return int(time.time() * 1000)


def _decode_vec4(raw_json: str) -> Tuple[float, float, float, float]:
    arr = json.loads(raw_json)
    if len(arr) != 4:
        raise CheckpointWalError(f"expected 4-element vector, got {len(arr)}")
    return (float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]))


class FarmCkptWalStore:
    """Transactional SQLite WAL store for calibration rules and yaw checkpoints."""

    def __init__(self, db_path: str | Path = ":memory:", default_farm_id: str = "NORTH-ARRAY-04") -> None:
        self.db_path = str(db_path)
        self.default_farm_id = default_farm_id
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, isolation_level=None, timeout=15.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        if self.db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS calibration_versions (
                farm_id TEXT NOT NULL, calib_version TEXT NOT NULL, scale_factor REAL NOT NULL,
                offset_kw REAL NOT NULL, learning_rate REAL NOT NULL, is_active INTEGER NOT NULL DEFAULT 0,
                created_ts_ms INTEGER NOT NULL, PRIMARY KEY (farm_id, calib_version)
            );
            CREATE TABLE IF NOT EXISTS checkpoint_state (
                farm_id TEXT PRIMARY KEY, calib_version TEXT NOT NULL, epoch_id INTEGER NOT NULL,
                lock_rev INTEGER NOT NULL, step_count INTEGER NOT NULL, weights_json TEXT NOT NULL,
                velocity_json TEXT NOT NULL, total_weight REAL NOT NULL, updated_ts_ms INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS checkpoint_history (
                history_id INTEGER PRIMARY KEY AUTOINCREMENT, farm_id TEXT NOT NULL,
                calib_version TEXT NOT NULL, epoch_id INTEGER NOT NULL, lock_rev INTEGER NOT NULL,
                step_count INTEGER NOT NULL, weights_json TEXT NOT NULL, velocity_json TEXT NOT NULL,
                total_weight REAL NOT NULL, created_ts_ms INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS shard_commit_log (
                farm_id TEXT NOT NULL, idempotency_key TEXT NOT NULL, shard_id TEXT NOT NULL,
                calib_version TEXT NOT NULL, epoch_id INTEGER NOT NULL, lock_rev INTEGER NOT NULL,
                status TEXT NOT NULL, delta_weights_json TEXT NOT NULL, weight_sum REAL NOT NULL,
                committed_ts_ms INTEGER NOT NULL, PRIMARY KEY (farm_id, idempotency_key)
            );
            """
        )

    def journal_mode(self) -> str:
        row = self._conn.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]).lower() if row else ""

    def close(self) -> None:
        self._conn.close()

    def _insert_history(
        self, farm_id: str, calib_version: str, epoch_id: int, lock_rev: int,
        step_count: int, weights_json: str, velocity_json: str, total_weight: float, ts: int,
    ) -> None:
        self._conn.execute(
            "INSERT INTO checkpoint_history (farm_id, calib_version, epoch_id, lock_rev, step_count, "
            "weights_json, velocity_json, total_weight, created_ts_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (farm_id, calib_version, epoch_id, lock_rev, step_count, weights_json, velocity_json, total_weight, ts),
        )

    def _row_to_snapshot(self, row: sqlite3.Row) -> CheckpointSnapshot:
        return CheckpointSnapshot(
            farm_id=str(row["farm_id"]), calib_version=str(row["calib_version"]),
            epoch_id=int(row["epoch_id"]), lock_rev=int(row["lock_rev"]),
            step_count=int(row["step_count"]), weights=_decode_vec4(str(row["weights_json"])),
            velocity=_decode_vec4(str(row["velocity_json"])), total_weight=float(row["total_weight"]),
            updated_ts_ms=int(row["updated_ts_ms"]),
        )

    def _row_to_rule(self, row: sqlite3.Row) -> CalibrationRule:
        return CalibrationRule(
            farm_id=str(row["farm_id"]), calib_version=str(row["calib_version"]),
            scale_factor=float(row["scale_factor"]), offset_kw=float(row["offset_kw"]),
            learning_rate=float(row["learning_rate"]), is_active=bool(row["is_active"]),
            created_ts_ms=int(row["created_ts_ms"]),
        )

    def _require_ckpt(self, farm_id: str) -> sqlite3.Row:
        row = self._conn.execute("SELECT * FROM checkpoint_state WHERE farm_id = ?", (farm_id,)).fetchone()
        if row is None:
            raise CheckpointWalError(f"checkpoint not found for farm {farm_id}")
        return row

    def ensure_initialized(
        self, farm_id: str | None = None, calib_version: str = "cal-v1.0.0",
        scale_factor: float = 1.0, offset_kw: float = 0.0, learning_rate: float = 0.025,
    ) -> CheckpointSnapshot:
        """Ensure a farm has an active calibration version and initial checkpoint row."""
        fid = farm_id or self.default_farm_id
        now = _now_ms()
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            existing = self._conn.execute("SELECT * FROM checkpoint_state WHERE farm_id = ?", (fid,)).fetchone()
            if existing is not None:
                self._conn.execute("COMMIT;")
                return self._row_to_snapshot(existing)
            self._conn.execute(
                "INSERT OR IGNORE INTO calibration_versions "
                "(farm_id, calib_version, scale_factor, offset_kw, learning_rate, is_active, created_ts_ms) "
                "VALUES (?, ?, ?, ?, ?, 1, ?)",
                (fid, calib_version, scale_factor, offset_kw, learning_rate, now),
            )
            default_w = json.dumps([0.45, 0.30, -0.15, -0.25])
            default_v = json.dumps([0.0, 0.0, 0.0, 0.0])
            self._conn.execute(
                "INSERT INTO checkpoint_state (farm_id, calib_version, epoch_id, lock_rev, step_count, "
                "weights_json, velocity_json, total_weight, updated_ts_ms) VALUES (?, ?, 1, 1, 0, ?, ?, 0.0, ?)",
                (fid, calib_version, default_w, default_v, now),
            )
            self._insert_history(fid, calib_version, 1, 1, 0, default_w, default_v, 0.0, now)
            row = self._require_ckpt(fid)
            self._conn.execute("COMMIT;")
            return self._row_to_snapshot(row)
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def load_checkpoint(self, farm_id: str | None = None) -> CheckpointSnapshot:
        return self._row_to_snapshot(self._require_ckpt(farm_id or self.default_farm_id))

    def get_active_calibration(self, farm_id: str | None = None) -> CalibrationRule:
        fid = farm_id or self.default_farm_id
        row = self._conn.execute(
            "SELECT * FROM calibration_versions WHERE farm_id = ? AND is_active = 1", (fid,)
        ).fetchone()
        if row is None:
            raise CheckpointWalError(f"no active calibration rule for farm {fid}")
        return self._row_to_rule(row)

    def register_calibration(self, rule: CalibrationRule, activate: bool = True) -> CalibrationRule:
        """Persist a new calibration rule version and optionally promote it atomically."""
        now = rule.created_ts_ms or _now_ms()
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            if activate:
                self._conn.execute("UPDATE calibration_versions SET is_active = 0 WHERE farm_id = ?", (rule.farm_id,))
            self._conn.execute(
                "INSERT INTO calibration_versions (farm_id, calib_version, scale_factor, offset_kw, "
                "learning_rate, is_active, created_ts_ms) VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(farm_id, calib_version) DO UPDATE SET scale_factor = excluded.scale_factor, "
                "offset_kw = excluded.offset_kw, learning_rate = excluded.learning_rate, is_active = excluded.is_active",
                (rule.farm_id, rule.calib_version, rule.scale_factor, rule.offset_kw, rule.learning_rate, 1 if activate else 0, now),
            )
            if activate:
                ckpt = self._conn.execute("SELECT * FROM checkpoint_state WHERE farm_id = ?", (rule.farm_id,)).fetchone()
                if ckpt is not None:
                    new_epoch, new_rev = int(ckpt["epoch_id"]) + 1, int(ckpt["lock_rev"]) + 1
                    zero_v = json.dumps([0.0, 0.0, 0.0, 0.0])
                    self._conn.execute(
                        "UPDATE checkpoint_state SET calib_version = ?, epoch_id = ?, lock_rev = ?, "
                        "velocity_json = ?, updated_ts_ms = ? WHERE farm_id = ?",
                        (rule.calib_version, new_epoch, new_rev, zero_v, now, rule.farm_id),
                    )
                    self._insert_history(
                        rule.farm_id, rule.calib_version, new_epoch, new_rev,
                        int(ckpt["step_count"]), str(ckpt["weights_json"]), zero_v, float(ckpt["total_weight"]), now,
                    )
            self._conn.execute("COMMIT;")
            return CalibrationRule(
                farm_id=rule.farm_id, calib_version=rule.calib_version, scale_factor=rule.scale_factor,
                offset_kw=rule.offset_kw, learning_rate=rule.learning_rate, is_active=activate, created_ts_ms=now,
            )
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def commit_shard_step(self, request: ShardCommitRequest) -> ShardCommitReceipt:
        """Commit a shard optimization step atomically with optimistic lock and idempotency."""
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            existing_log = self._conn.execute(
                "SELECT * FROM shard_commit_log WHERE farm_id = ? AND idempotency_key = ?",
                (request.farm_id, request.idempotency_key),
            ).fetchone()
            ckpt = self._require_ckpt(request.farm_id)
            if existing_log is not None and str(existing_log["status"]) == "COMMITTED":
                snap = self._row_to_snapshot(ckpt)
                self._conn.execute("COMMIT;")
                return ShardCommitReceipt(
                    farm_id=request.farm_id, idempotency_key=request.idempotency_key,
                    shard_id=str(existing_log["shard_id"]), calib_version=str(existing_log["calib_version"]),
                    epoch_id=int(existing_log["epoch_id"]), lock_rev=snap.lock_rev,
                    step_count=snap.step_count, deduplicated=True, weights=snap.weights,
                )

            current_rev = int(ckpt["lock_rev"])
            if request.expected_lock_rev != current_rev:
                raise OptimisticLockConflictError(f"expected_lock_rev {request.expected_lock_rev} != current {current_rev}")
            if request.calib_version != str(ckpt["calib_version"]) or request.epoch_id != int(ckpt["epoch_id"]):
                raise StaleCalibrationCommitError(
                    f"commit ({request.calib_version}, epoch={request.epoch_id}) != active ({ckpt['calib_version']}, epoch={ckpt['epoch_id']})"
                )

            new_rev = current_rev + 1
            new_total_weight = float(ckpt["total_weight"]) + request.applied_weight
            w_json, v_json = json.dumps(list(request.next_state.weights)), json.dumps(list(request.next_state.velocity))
            d_json, ts = json.dumps(list(request.delta_weights)), request.committed_ts_ms or _now_ms()
            self._conn.execute(
                "UPDATE checkpoint_state SET lock_rev = ?, step_count = ?, weights_json = ?, "
                "velocity_json = ?, total_weight = ?, updated_ts_ms = ? WHERE farm_id = ?",
                (new_rev, request.next_state.step_count, w_json, v_json, new_total_weight, ts, request.farm_id),
            )
            self._insert_history(
                request.farm_id, request.calib_version, request.epoch_id, new_rev,
                request.next_state.step_count, w_json, v_json, new_total_weight, ts,
            )
            self._conn.execute(
                "INSERT INTO shard_commit_log (farm_id, idempotency_key, shard_id, calib_version, epoch_id, "
                "lock_rev, status, delta_weights_json, weight_sum, committed_ts_ms) VALUES (?, ?, ?, ?, ?, ?, 'COMMITTED', ?, ?, ?)",
                (request.farm_id, request.idempotency_key, request.shard_id, request.calib_version, request.epoch_id, new_rev, d_json, request.applied_weight, ts),
            )
            self._conn.execute("COMMIT;")
            return ShardCommitReceipt(
                farm_id=request.farm_id, idempotency_key=request.idempotency_key, shard_id=request.shard_id,
                calib_version=request.calib_version, epoch_id=request.epoch_id, lock_rev=new_rev,
                step_count=request.next_state.step_count, deduplicated=False, weights=request.next_state.weights,
            )
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def get_commit_log_row_id(self, farm_id: str, idempotency_key: str) -> int | None:
        """Return the rowid of a committed shard log entry, or None when absent."""
        row = self._conn.execute(
            "SELECT rowid AS rid FROM shard_commit_log WHERE farm_id = ? AND idempotency_key = ?",
            (farm_id, idempotency_key),
        ).fetchone()
        return int(row["rid"]) if row is not None else None

    def retract_shard(self, farm_id: str, idempotency_key: str, expected_lock_rev: int) -> RetractionReceipt:
        """Reverse a previously committed shard delta from the persisted checkpoint."""
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            ckpt = self._require_ckpt(farm_id)
            current_rev = int(ckpt["lock_rev"])
            if expected_lock_rev != current_rev:
                raise OptimisticLockConflictError(f"expected_lock_rev {expected_lock_rev} != current {current_rev}")
            log_row = self._conn.execute(
                "SELECT * FROM shard_commit_log WHERE farm_id = ? AND idempotency_key = ?", (farm_id, idempotency_key)
            ).fetchone()
            if log_row is None:
                raise CheckpointWalError(f"commit key {idempotency_key} not found")
            if str(log_row["status"]) != "COMMITTED":
                raise CheckpointWalError(f"commit key {idempotency_key} already {log_row['status']}")

            delta = _decode_vec4(str(log_row["delta_weights_json"]))
            cur_w = _decode_vec4(str(ckpt["weights_json"]))
            restored = tuple(w - d for w, d in zip(cur_w, delta))
            restored_vec = (restored[0], restored[1], restored[2], restored[3])
            new_rev = current_rev + 1
            new_total_w = max(0.0, float(ckpt["total_weight"]) - float(log_row["weight_sum"]))
            self._conn.execute(
                "UPDATE shard_commit_log SET status = 'RETRACTED' WHERE farm_id = ? AND idempotency_key = ?",
                (farm_id, idempotency_key),
            )
            self._conn.execute(
                "UPDATE checkpoint_state SET lock_rev = ?, weights_json = ?, total_weight = ?, updated_ts_ms = ? WHERE farm_id = ?",
                (new_rev, json.dumps(list(restored_vec)), new_total_w, _now_ms(), farm_id),
            )
            self._conn.execute("COMMIT;")
            return RetractionReceipt(
                farm_id=farm_id, idempotency_key=idempotency_key, shard_id=str(log_row["shard_id"]),
                calib_version=str(ckpt["calib_version"]), new_lock_rev=new_rev,
                reverted_delta=delta, restored_weights=restored_vec,
            )
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise

    def rollback_calibration(self, farm_id: str, target_calib_version: str, expected_lock_rev: int) -> RollbackSnapshot:
        """Roll back active calibration version, bump epoch_id, and isolate stale commits."""
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            ckpt = self._require_ckpt(farm_id)
            current_rev = int(ckpt["lock_rev"])
            if expected_lock_rev != current_rev:
                raise OptimisticLockConflictError(f"expected_lock_rev {expected_lock_rev} != current {current_rev}")
            rule_row = self._conn.execute(
                "SELECT * FROM calibration_versions WHERE farm_id = ? AND calib_version = ?", (farm_id, target_calib_version)
            ).fetchone()
            if rule_row is None:
                raise CheckpointWalError(f"target calibration {target_calib_version} not found")

            prev_version = str(ckpt["calib_version"])
            hist_row = self._conn.execute(
                "SELECT * FROM checkpoint_history WHERE farm_id = ? AND calib_version = ? ORDER BY history_id DESC LIMIT 1",
                (farm_id, target_calib_version),
            ).fetchone()
            weights = _decode_vec4(str(hist_row["weights_json"])) if hist_row else (0.45, 0.30, -0.15, -0.25)
            step_count = int(hist_row["step_count"]) if hist_row else 0
            total_weight = float(hist_row["total_weight"]) if hist_row else 0.0
            new_epoch, new_rev, now = int(ckpt["epoch_id"]) + 1, current_rev + 1, _now_ms()
            w_json, v_json = json.dumps(list(weights)), json.dumps([0.0, 0.0, 0.0, 0.0])

            self._conn.execute("UPDATE calibration_versions SET is_active = 0 WHERE farm_id = ?", (farm_id,))
            self._conn.execute(
                "UPDATE calibration_versions SET is_active = 1 WHERE farm_id = ? AND calib_version = ?",
                (farm_id, target_calib_version),
            )
            cur = self._conn.execute(
                "UPDATE shard_commit_log SET status = 'ROLLED_BACK_ISOLATED' "
                "WHERE farm_id = ? AND calib_version != ? AND status = 'COMMITTED'",
                (farm_id, target_calib_version),
            )
            invalidated_count = cur.rowcount or 0
            self._conn.execute(
                "UPDATE checkpoint_state SET calib_version = ?, epoch_id = ?, lock_rev = ?, step_count = ?, "
                "weights_json = ?, velocity_json = ?, total_weight = ?, updated_ts_ms = ? WHERE farm_id = ?",
                (target_calib_version, new_epoch, new_rev, step_count, w_json, v_json, total_weight, now, farm_id),
            )
            self._insert_history(farm_id, target_calib_version, new_epoch, new_rev, step_count, w_json, v_json, total_weight, now)
            updated_ckpt = self._require_ckpt(farm_id)
            updated_rule = self._conn.execute(
                "SELECT * FROM calibration_versions WHERE farm_id = ? AND calib_version = ?", (farm_id, target_calib_version)
            ).fetchone()
            self._conn.execute("COMMIT;")
            return RollbackSnapshot(
                farm_id=farm_id, previous_calib_version=prev_version,
                restored_rule=self._row_to_rule(updated_rule),
                checkpoint=self._row_to_snapshot(updated_ckpt), invalidated_commits=invalidated_count,
            )
        except Exception:
            self._conn.execute("ROLLBACK;")
            raise
