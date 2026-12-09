"""Durable SQLite store for shard rally assembly, batch barriers, and settlement audit."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, List, Tuple

from .contracts import (
    BATCH_SETTLED,
    BATCH_WAITING,
    BatchAssemblyState,
    BatchManifestConflictError,
    BatchSettlementReceipt,
    ShardIntakeReceipt,
    ShardManifest,
    ShardManifestConflictError,
    TideRallyError,
)


def _now_ms() -> int:
    return int(time.time() * 1000)


def canonical_payload_hash(payload: Any) -> str:
    """Stable SHA-256 over a deterministically serialized shard payload."""
    import hashlib

    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class TideRallyStore:
    """Transactional persistence of partially assembled batches and settlement records.

    Uses the same WAL-mode SQLite file as the checkpoint ledger when a path is given,
    over an independent connection (never sharing an open transaction, so no cross-
    connection deadlock). For ``:memory:`` a private shared-cache in-memory database is
    created for this store alone.
    """

    _memory_seq = 0
    _memory_lock = threading.Lock()

    def __init__(self, db_path: str | Path = ":memory:", default_farm_id: str = "NORTH-ARRAY-04") -> None:
        self.db_path = str(db_path)
        self.default_farm_id = default_farm_id
        if self.db_path == ":memory:":
            with TideRallyStore._memory_lock:
                TideRallyStore._memory_seq += 1
                token = f"rally-{TideRallyStore._memory_seq}-{uuid.uuid4().hex}"
            # Shared cache + named memory DB keeps the single connection's rows alive
            # while remaining invisible to every other connection.
            self._conn = sqlite3.connect(
                f"file:{token}?mode=memory&cache=shared",
                uri=True, isolation_level=None, timeout=15.0, check_same_thread=False,
            )
        else:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(
                self.db_path, isolation_level=None, timeout=15.0, check_same_thread=False
            )
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._init_schema()

    def _rollback_safe(self) -> None:
        """Roll back an open transaction without masking the original exception."""
        try:
            self._conn.execute("ROLLBACK;")
        except sqlite3.OperationalError:
            pass

    def close(self) -> None:
        self._conn.close()

    def journal_mode(self) -> str:
        row = self._conn.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]).lower() if row else ""

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS rally_batches (
                farm_id TEXT NOT NULL,
                batch_id TEXT NOT NULL,
                expected_shard_count INTEGER NOT NULL,
                round_seq INTEGER NOT NULL,
                settle_lane TEXT NOT NULL,
                expected_shard_ids_json TEXT NOT NULL,
                depends_on_json TEXT NOT NULL,
                cutoff_ts_ms INTEGER,
                status TEXT NOT NULL,
                created_ts_ms INTEGER NOT NULL,
                updated_ts_ms INTEGER NOT NULL,
                settled_ts_ms INTEGER,
                settlement_idempotency_key TEXT,
                PRIMARY KEY (farm_id, batch_id)
            );
            CREATE TABLE IF NOT EXISTS rally_shards (
                farm_id TEXT NOT NULL,
                batch_id TEXT NOT NULL,
                shard_id TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                payload_hash TEXT NOT NULL,
                sample_count INTEGER NOT NULL,
                intake_status TEXT NOT NULL,
                duplicate_attempts INTEGER NOT NULL DEFAULT 0,
                first_seen_ts_ms INTEGER NOT NULL,
                last_seen_ts_ms INTEGER NOT NULL,
                PRIMARY KEY (farm_id, batch_id, shard_id),
                UNIQUE (farm_id, idempotency_key)
            );
            CREATE TABLE IF NOT EXISTS rally_settlement_log (
                farm_id TEXT NOT NULL,
                batch_id TEXT NOT NULL,
                settle_lane TEXT NOT NULL,
                round_seq INTEGER NOT NULL,
                shard_count INTEGER NOT NULL,
                status TEXT NOT NULL,
                lock_rev INTEGER,
                step_count INTEGER,
                weights_json TEXT,
                applied_weight REAL,
                settlement_idempotency_key TEXT NOT NULL,
                shard_commit_log_id INTEGER,
                committed_ts_ms INTEGER NOT NULL,
                PRIMARY KEY (farm_id, batch_id)
            );
            """
        )

    # ------------------------------------------------------------------ manifest
    def register_batch(self, manifest: ShardManifest) -> BatchAssemblyState:
        """Persist (or reconcile) a batch declaration inside an immediate transaction."""
        manifest.validate()
        now = _now_ms()
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            row = self._conn.execute(
                "SELECT * FROM rally_batches WHERE farm_id = ? AND batch_id = ?",
                (manifest.farm_id, manifest.batch_id),
            ).fetchone()
            ids_json = json.dumps(list(manifest.expected_shard_ids))
            deps_json = json.dumps(list(manifest.depends_on_batch_ids))
            lane = manifest.effective_lane()
            if row is None:
                self._conn.execute(
                    "INSERT INTO rally_batches (farm_id, batch_id, expected_shard_count, round_seq, settle_lane, "
                    "expected_shard_ids_json, depends_on_json, cutoff_ts_ms, status, created_ts_ms, updated_ts_ms) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        manifest.farm_id, manifest.batch_id, manifest.expected_shard_count, manifest.round_seq,
                        lane, ids_json, deps_json, manifest.cutoff_ts_ms, BATCH_WAITING, now, now,
                    ),
                )
            else:
                self._reconcile_manifest(row, manifest, ids_json, deps_json, lane)
            state = self._load_state_locked(manifest.farm_id, manifest.batch_id)
            self._conn.execute("COMMIT;")
            return state
        except Exception:
            self._rollback_safe()
            raise

    def _reconcile_manifest(
        self,
        row: sqlite3.Row,
        manifest: ShardManifest,
        ids_json: str,
        deps_json: str,
        lane: str,
    ) -> None:
        conflicts = []
        if int(row["expected_shard_count"]) != manifest.expected_shard_count:
            conflicts.append("expected_shard_count")
        if str(row["expected_shard_ids_json"]) != ids_json:
            conflicts.append("expected_shard_ids")
        if str(row["depends_on_json"]) != deps_json:
            conflicts.append("depends_on_batch_ids")
        if str(row["settle_lane"]) != lane:
            conflicts.append("settle_lane")
        cutoff_row = row["cutoff_ts_ms"]
        if cutoff_row is not None and manifest.cutoff_ts_ms is not None and int(cutoff_row) != manifest.cutoff_ts_ms:
            conflicts.append("cutoff_ts_ms")
        if conflicts:
            raise BatchManifestConflictError(
                f"batch {manifest.batch_id} redeclared with conflicting fields: {', '.join(conflicts)}"
            )
        if int(row["round_seq"]) != manifest.round_seq:
            # round_seq is an ordering hint; keep the earliest declared value.
            pass
        self._conn.execute(
            "UPDATE rally_batches SET round_seq = ?, cutoff_ts_ms = COALESCE(cutoff_ts_ms, ?), updated_ts_ms = ? "
            "WHERE farm_id = ? AND batch_id = ?",
            (min(int(row["round_seq"]), manifest.round_seq), manifest.cutoff_ts_ms, _now_ms(),
             manifest.farm_id, manifest.batch_id),
        )

    # -------------------------------------------------------------------- intake
    def accept_shard(
        self,
        manifest: ShardManifest,
        shard_id: str,
        idempotency_key: str,
        payload: Any,
        sample_count: int,
    ) -> ShardIntakeReceipt:
        """Durably accept one shard, returning a RECEIVED or de-duplicated DUPLICATE receipt."""
        manifest.validate()
        if not shard_id.strip():
            raise TideRallyError("shard_id must be non-empty")
        if not idempotency_key.strip():
            raise TideRallyError("idempotency_key must be non-empty")
        if sample_count < 0:
            raise TideRallyError("sample_count must be non-negative")
        payload_hash = canonical_payload_hash(payload)
        now = _now_ms()

        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            batch_row = self._conn.execute(
                "SELECT * FROM rally_batches WHERE farm_id = ? AND batch_id = ?",
                (manifest.farm_id, manifest.batch_id),
            ).fetchone()
            if batch_row is None:
                # Auto-register on first sight so a single-call client stays simple.
                self._rollback_safe()
                self.register_batch(manifest)
                self._conn.execute("BEGIN IMMEDIATE;")
                batch_row = self._conn.execute(
                    "SELECT * FROM rally_batches WHERE farm_id = ? AND batch_id = ?",
                    (manifest.farm_id, manifest.batch_id),
                ).fetchone()
            if str(batch_row["status"]) == BATCH_SETTLED:
                raise TideRallyError(
                    f"batch {manifest.batch_id} already settled; shard {shard_id} cannot join a closed round"
                )

            existing = self._conn.execute(
                "SELECT * FROM rally_shards WHERE farm_id = ? AND batch_id = ? AND shard_id = ?",
                (manifest.farm_id, manifest.batch_id, shard_id),
            ).fetchone()
            if existing is not None:
                if str(existing["payload_hash"]) != payload_hash:
                    raise ShardManifestConflictError(
                        f"shard {shard_id} of batch {manifest.batch_id} retried with a different payload"
                    )
                dup = int(existing["duplicate_attempts"]) + 1
                self._conn.execute(
                    "UPDATE rally_shards SET duplicate_attempts = ?, last_seen_ts_ms = ? "
                    "WHERE farm_id = ? AND batch_id = ? AND shard_id = ?",
                    (dup, now, manifest.farm_id, manifest.batch_id, shard_id),
                )
                intake_status = "DUPLICATE"
            else:
                try:
                    self._conn.execute(
                        "INSERT INTO rally_shards (farm_id, batch_id, shard_id, idempotency_key, payload_json, "
                        "payload_hash, sample_count, intake_status, duplicate_attempts, first_seen_ts_ms, last_seen_ts_ms) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, 'RECEIVED', 0, ?, ?)",
                        (
                            manifest.farm_id, manifest.batch_id, shard_id, idempotency_key,
                            json.dumps(payload, sort_keys=True), payload_hash, sample_count, now, now,
                        ),
                    )
                except sqlite3.IntegrityError as exc:
                    raise TideRallyError(
                        f"idempotency_key {idempotency_key} already bound to another shard: {exc}"
                    ) from exc
                intake_status = "RECEIVED"
                dup = 0
                self._conn.execute(
                    "UPDATE rally_batches SET updated_ts_ms = ? WHERE farm_id = ? AND batch_id = ?",
                    (now, manifest.farm_id, manifest.batch_id),
                )

            state = self._load_state_locked(manifest.farm_id, manifest.batch_id)
            self._conn.execute("COMMIT;")
            return ShardIntakeReceipt(
                farm_id=manifest.farm_id,
                batch_id=manifest.batch_id,
                shard_id=shard_id,
                idempotency_key=idempotency_key,
                intake_status=intake_status,
                duplicate_attempts=dup,
                received_shard_ids=state.received_shard_ids,
                expected_shard_count=manifest.expected_shard_count,
                batch_complete=state.is_complete,
                sample_count=sample_count,
            )
        except Exception:
            self._rollback_safe()
            raise

    # -------------------------------------------------------------------- reads
    def _load_state_locked(self, farm_id: str, batch_id: str) -> BatchAssemblyState:
        row = self._conn.execute(
            "SELECT * FROM rally_batches WHERE farm_id = ? AND batch_id = ?", (farm_id, batch_id)
        ).fetchone()
        if row is None:
            raise TideRallyError(f"batch {batch_id} not found for farm {farm_id}")
        return self._row_to_state(row)

    def get_batch_state(self, farm_id: str, batch_id: str) -> BatchAssemblyState:
        return self._load_state_locked(farm_id, batch_id)

    def list_batch_states(self, farm_id: str) -> List[BatchAssemblyState]:
        rows = self._conn.execute(
            "SELECT * FROM rally_batches WHERE farm_id = ? ORDER BY settle_lane, round_seq, batch_id",
            (farm_id,),
        ).fetchall()
        return [self._row_to_state(row) for row in rows]

    def _row_to_state(self, row: sqlite3.Row) -> BatchAssemblyState:
        expected_ids = tuple(json.loads(str(row["expected_shard_ids_json"])))
        deps = tuple(json.loads(str(row["depends_on_json"])))
        cutoff = row["cutoff_ts_ms"]
        manifest = ShardManifest(
            batch_id=str(row["batch_id"]),
            farm_id=str(row["farm_id"]),
            expected_shard_count=int(row["expected_shard_count"]),
            round_seq=int(row["round_seq"]),
            settle_lane=str(row["settle_lane"]),
            expected_shard_ids=expected_ids,
            depends_on_batch_ids=deps,
            cutoff_ts_ms=int(cutoff) if cutoff is not None else None,
        )
        shard_rows = self._conn.execute(
            "SELECT shard_id FROM rally_shards WHERE farm_id = ? AND batch_id = ? ORDER BY shard_id",
            (manifest.farm_id, manifest.batch_id),
        ).fetchall()
        received = tuple(str(r["shard_id"]) for r in shard_rows)
        dup_total = self._conn.execute(
            "SELECT COALESCE(SUM(duplicate_attempts), 0) AS d FROM rally_shards WHERE farm_id = ? AND batch_id = ?",
            (manifest.farm_id, manifest.batch_id),
        ).fetchone()
        return BatchAssemblyState(
            manifest=manifest,
            status=str(row["status"]),
            received_shard_ids=received,
            duplicate_attempts=int(dup_total["d"]),
        )

    def load_shard_payloads(self, farm_id: str, batch_id: str) -> List[Tuple[str, str, Any]]:
        """Return (shard_id, idempotency_key, payload) pairs in canonical shard order."""
        rows = self._conn.execute(
            "SELECT shard_id, idempotency_key, payload_json FROM rally_shards "
            "WHERE farm_id = ? AND batch_id = ? ORDER BY shard_id",
            (farm_id, batch_id),
        ).fetchall()
        return [(str(r["shard_id"]), str(r["idempotency_key"]), json.loads(str(r["payload_json"]))) for r in rows]

    def count_shard_rows(self, farm_id: str, batch_id: str | None = None) -> int:
        if batch_id is None:
            row = self._conn.execute(
                "SELECT COUNT(*) AS c FROM rally_shards WHERE farm_id = ?", (farm_id,)
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT COUNT(*) AS c FROM rally_shards WHERE farm_id = ? AND batch_id = ?",
                (farm_id, batch_id),
            ).fetchone()
        return int(row["c"])

    # -------------------------------------------------------------- settlement
    def get_settlement(self, farm_id: str, batch_id: str) -> BatchSettlementReceipt | None:
        row = self._conn.execute(
            "SELECT * FROM rally_settlement_log WHERE farm_id = ? AND batch_id = ?", (farm_id, batch_id)
        ).fetchone()
        if row is None:
            return None
        return self._row_to_settlement(row)

    def _row_to_settlement(self, row: sqlite3.Row) -> BatchSettlementReceipt:
        weights: Tuple[float, float, float, float] | None = None
        if row["weights_json"]:
            parsed = json.loads(str(row["weights_json"]))
            weights = (float(parsed[0]), float(parsed[1]), float(parsed[2]), float(parsed[3]))
        state = self._load_state_locked(str(row["farm_id"]), str(row["batch_id"]))
        return BatchSettlementReceipt(
            farm_id=str(row["farm_id"]),
            batch_id=str(row["batch_id"]),
            settle_lane=str(row["settle_lane"]),
            round_seq=int(row["round_seq"]),
            status=str(row["status"]),
            received_shard_ids=state.received_shard_ids,
            missing_shard_ids=state.missing_shard_ids,
            lock_rev=int(row["lock_rev"]) if row["lock_rev"] is not None else None,
            step_count=int(row["step_count"]) if row["step_count"] is not None else None,
            weights=weights,
            applied_weight=float(row["applied_weight"]) if row["applied_weight"] is not None else None,
            settlement_idempotency_key=str(row["settlement_idempotency_key"]),
            shard_commit_log_id=int(row["shard_commit_log_id"]) if row["shard_commit_log_id"] is not None else None,
        )

    def record_settlement(
        self,
        manifest: ShardManifest,
        lock_rev: int,
        step_count: int,
        weights: Tuple[float, float, float, float],
        applied_weight: float,
        settlement_idempotency_key: str,
        shard_commit_log_id: int | None,
        committed_ts_ms: int,
    ) -> BatchSettlementReceipt:
        """Mark a batch SETTLED and append its audit row idempotently."""
        self._conn.execute("BEGIN IMMEDIATE;")
        try:
            existing = self._conn.execute(
                "SELECT * FROM rally_settlement_log WHERE farm_id = ? AND batch_id = ?",
                (manifest.farm_id, manifest.batch_id),
            ).fetchone()
            if existing is not None:
                self._conn.execute("COMMIT;")
                return self._row_to_settlement(existing)
            self._conn.execute(
                "INSERT INTO rally_settlement_log (farm_id, batch_id, settle_lane, round_seq, shard_count, status, "
                "lock_rev, step_count, weights_json, applied_weight, settlement_idempotency_key, "
                "shard_commit_log_id, committed_ts_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    manifest.farm_id, manifest.batch_id, manifest.effective_lane(), manifest.round_seq,
                    manifest.expected_shard_count, BATCH_SETTLED, lock_rev, step_count,
                    json.dumps(list(weights)), applied_weight, settlement_idempotency_key,
                    shard_commit_log_id, committed_ts_ms,
                ),
            )
            self._conn.execute(
                "UPDATE rally_batches SET status = ?, settled_ts_ms = ?, settlement_idempotency_key = ?, "
                "updated_ts_ms = ? WHERE farm_id = ? AND batch_id = ?",
                (BATCH_SETTLED, committed_ts_ms, settlement_idempotency_key, committed_ts_ms,
                 manifest.farm_id, manifest.batch_id),
            )
            state = self._load_state_locked(manifest.farm_id, manifest.batch_id)
            self._conn.execute("COMMIT;")
            return BatchSettlementReceipt(
                farm_id=manifest.farm_id,
                batch_id=manifest.batch_id,
                settle_lane=manifest.effective_lane(),
                round_seq=manifest.round_seq,
                status=BATCH_SETTLED,
                received_shard_ids=state.received_shard_ids,
                missing_shard_ids=(),
                lock_rev=lock_rev,
                step_count=step_count,
                weights=weights,
                applied_weight=applied_weight,
                settlement_idempotency_key=settlement_idempotency_key,
                shard_commit_log_id=shard_commit_log_id,
            )
        except Exception:
            self._rollback_safe()
            raise

    def list_settlements(self, farm_id: str) -> List[BatchSettlementReceipt]:
        rows = self._conn.execute(
            "SELECT * FROM rally_settlement_log WHERE farm_id = ? ORDER BY committed_ts_ms, batch_id", (farm_id,)
        ).fetchall()
        return [self._row_to_settlement(row) for row in rows]
