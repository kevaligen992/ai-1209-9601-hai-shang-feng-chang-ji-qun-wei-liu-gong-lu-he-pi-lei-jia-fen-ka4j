"""Standard-library ThreadingHTTPServer API for offshore wake reduction diagnostics."""

from __future__ import annotations

import json
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Tuple
from urllib.parse import urlparse

from offshore_wake_reduce.coordinator import FarmCoordinator, build_synthetic_scada_stream
from offshore_wake_reduce.farm_ckpt_wal.contracts import (
    CheckpointWalError,
    OptimisticLockConflictError,
    StaleCalibrationCommitError,
)
from offshore_wake_reduce.nacelle_intake.contracts import ScadaSlotSample
from offshore_wake_reduce.tide_rally_gate import (
    ShardManifest,
    ShardManifestConflictError,
    TideRallyError,
)


REGISTERED_ROUTES: Tuple[Dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Readiness and active calibration lock status"},
    {"method": "GET", "path": "/routes", "summary": "List registered HTTP API routes"},
    {"method": "POST", "path": "/api/v1/shards/reduce", "summary": "Run masked reduction and WAL commit"},
    {"method": "POST", "path": "/api/v1/calibration/rollback", "summary": "Roll back calibration rule version"},
    {"method": "POST", "path": "/api/v1/parity/probe", "summary": "Run multi-topology parity probe"},
    {"method": "POST", "path": "/api/v1/rally/shards", "summary": "Durably accept one shard into a batch barrier and sweep settlements"},
    {"method": "POST", "path": "/api/v1/rally/sweep", "summary": "Re-adjudicate batch barriers and settle releasable rounds"},
    {"method": "GET", "path": "/api/v1/rally/batches", "summary": "List durable batch assembly and settlement state"},
)


def _sample_from_dict(item: Dict[str, Any], default_calib: str) -> ScadaSlotSample:
    return ScadaSlotSample(
        turbine_id=str(item["turbine_id"]),
        shard_id=str(item.get("shard_id", "shard-01")),
        slot_index=int(item.get("slot_index", 0)),
        timestamp_ms=int(item["timestamp_ms"]),
        wind_speed_mps=float(item["wind_speed_mps"]),
        active_power_kw=float(item["active_power_kw"]),
        turbulence_intensity=float(item.get("turbulence_intensity", 0.1)),
        yaw_error_deg=float(item.get("yaw_error_deg", 0.0)),
        slot_active=bool(item.get("slot_active", True)),
        is_padding=bool(item.get("is_padding", False)),
        calib_version=str(item.get("calib_version", default_calib)),
        slot_weight=float(item.get("slot_weight", 1.0)),
    )


class WakeApiRouter:
    """Framework-free request dispatcher returning (status_code, json_payload)."""

    def __init__(self, coordinator: FarmCoordinator) -> None:
        self.coordinator = coordinator

    def dispatch(self, method: str, raw_path: str, payload: Dict[str, Any] | None = None) -> Tuple[int, Dict[str, Any]]:
        path = urlparse(raw_path).path
        verb = method.upper()
        body = payload or {}

        if verb == "GET" and path == "/healthz":
            status = self.coordinator.current_status()
            return 200, {"status": "ok", **status}

        if verb == "GET" and path == "/routes":
            return 200, {"routes": list(REGISTERED_ROUTES)}

        if verb == "POST" and path == "/api/v1/shards/reduce":
            return self._handle_reduce(body)

        if verb == "POST" and path == "/api/v1/calibration/rollback":
            return self._handle_rollback(body)

        if verb == "POST" and path == "/api/v1/parity/probe":
            return self._handle_parity(body)

        if verb == "POST" and path == "/api/v1/rally/shards":
            return self._handle_rally_shard(body)

        if verb == "POST" and path == "/api/v1/rally/sweep":
            return self._handle_rally_sweep(body)

        if verb == "GET" and path == "/api/v1/rally/batches":
            return self._handle_rally_batches(raw_path)

        return 404, {"error": "not_found", "method": verb, "path": path}

    def _handle_reduce(self, body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        try:
            default_cal = self.coordinator.intake.policy.calib_version
            raw_samples = body.get("samples")
            if not isinstance(raw_samples, list) or not raw_samples:
                return 400, {"error": "invalid_request", "detail": "samples must be a non-empty list"}
            samples: List[ScadaSlotSample] = [_sample_from_dict(item, default_cal) for item in raw_samples]
            idem_key = str(body.get("idempotency_key", "")).strip()
            if not idem_key:
                return 400, {"error": "invalid_request", "detail": "idempotency_key is required"}
            shard_id = str(body.get("shard_id", "http-shard"))
            expected_rev = body.get("expected_lock_rev")
            cutoff_ts = body.get("cutoff_ts_ms")
            result = self.coordinator.process_and_commit(
                samples=samples,
                idempotency_key=idem_key,
                shard_id=shard_id,
                expected_lock_rev=int(expected_rev) if expected_rev is not None else None,
                cutoff_ts_ms=int(cutoff_ts) if cutoff_ts is not None else None,
            )
            return 200, result
        except OptimisticLockConflictError as exc:
            return 409, {"error": "optimistic_lock_conflict", "detail": str(exc)}
        except (CheckpointWalError, KeyError, TypeError, ValueError) as exc:
            return 400, {"error": "bad_request", "detail": str(exc)}

    def _handle_rollback(self, body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        try:
            target = str(body.get("target_calib_version", "")).strip()
            if not target:
                return 400, {"error": "invalid_request", "detail": "target_calib_version is required"}
            if "expected_lock_rev" not in body:
                return 400, {"error": "invalid_request", "detail": "expected_lock_rev is required"}
            rb = self.coordinator.rollback_calibration(
                target_calib_version=target,
                expected_lock_rev=int(body["expected_lock_rev"]),
            )
            return 200, {
                "farm_id": rb.farm_id,
                "previous_calib_version": rb.previous_calib_version,
                "restored_calib_version": rb.restored_rule.calib_version,
                "epoch_id": rb.checkpoint.epoch_id,
                "lock_rev": rb.checkpoint.lock_rev,
                "invalidated_commits": rb.invalidated_commits,
            }
        except OptimisticLockConflictError as exc:
            return 409, {"error": "optimistic_lock_conflict", "detail": str(exc)}
        except (CheckpointWalError, TypeError, ValueError) as exc:
            return 400, {"error": "bad_request", "detail": str(exc)}

    def _handle_parity(self, body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        try:
            default_cal = self.coordinator.intake.policy.calib_version
            raw_samples = body.get("samples")
            if isinstance(raw_samples, list) and raw_samples:
                samples = [_sample_from_dict(item, default_cal) for item in raw_samples]
            else:
                count = int(body.get("synthetic_count", 12))
                samples = build_synthetic_scada_stream(count=count, calib_version=default_cal)
            report = self.coordinator.probe.verify_parity(samples)
            return 200, asdict(report)
        except (KeyError, TypeError, ValueError, AssertionError) as exc:
            return 400, {"error": "bad_request", "detail": str(exc)}

    def _manifest_from_body(self, body: Dict[str, Any]) -> ShardManifest:
        batch_id = str(body.get("batch_id", "")).strip()
        if not batch_id:
            raise TideRallyError("batch_id is required")
        raw_expected = body.get("expected_shard_ids")
        expected_ids: Tuple[str, ...] = ()
        if isinstance(raw_expected, list) and raw_expected:
            expected_ids = tuple(str(item) for item in raw_expected)
        if expected_ids:
            expected_count = len(expected_ids)
        else:
            expected_count = int(body.get("expected_shard_count", 0))
        raw_deps = body.get("depends_on_batch_ids", ())
        deps = tuple(str(item) for item in raw_deps) if isinstance(raw_deps, list) else ()
        cutoff = body.get("cutoff_ts_ms")
        return ShardManifest(
            batch_id=batch_id,
            farm_id=self.coordinator.farm_id,
            expected_shard_count=expected_count,
            round_seq=int(body.get("round_seq", 0)),
            settle_lane=str(body.get("settle_lane", "")),
            expected_shard_ids=expected_ids,
            depends_on_batch_ids=deps,
            cutoff_ts_ms=int(cutoff) if cutoff is not None else None,
        )

    def _handle_rally_shard(self, body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        try:
            manifest = self._manifest_from_body(body)
            shard_id = str(body.get("shard_id", "")).strip()
            if not shard_id:
                return 400, {"error": "invalid_request", "detail": "shard_id is required"}
            idem_key = str(body.get("idempotency_key", "")).strip()
            if not idem_key:
                return 400, {"error": "invalid_request", "detail": "idempotency_key is required"}
            raw_samples = body.get("samples")
            if not isinstance(raw_samples, list) or not raw_samples:
                return 400, {"error": "invalid_request", "detail": "samples must be a non-empty list"}
            default_cal = self.coordinator.intake.policy.calib_version
            samples = [_sample_from_dict(item, default_cal) for item in raw_samples]
            result = self.coordinator.submit_rally_shard(
                manifest=manifest, shard_id=shard_id,
                idempotency_key=idem_key, samples=samples,
            )
            return 200, result
        except ShardManifestConflictError as exc:
            return 409, {"error": "shard_manifest_conflict", "detail": str(exc)}
        except StaleCalibrationCommitError as exc:
            return 409, {"error": "stale_calibration_fenced", "detail": str(exc)}
        except (TideRallyError, KeyError, TypeError, ValueError) as exc:
            return 400, {"error": "bad_request", "detail": str(exc)}

    def _handle_rally_sweep(self, body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
        try:
            receipts = self.coordinator.settle_rally_batches()
            return 200, {"farm_id": self.coordinator.farm_id, "sweep": [asdict(item) for item in receipts]}
        except StaleCalibrationCommitError as exc:
            return 409, {"error": "stale_calibration_fenced", "detail": str(exc)}
        except OptimisticLockConflictError as exc:
            return 409, {"error": "optimistic_lock_conflict", "detail": str(exc)}
        except (CheckpointWalError, TideRallyError) as exc:
            return 400, {"error": "bad_request", "detail": str(exc)}

    def _handle_rally_batches(self, raw_path: str) -> Tuple[int, Dict[str, Any]]:
        from urllib.parse import parse_qs

        query = parse_qs(urlparse(raw_path).query)
        batch_ids = query.get("batch_id")
        if batch_ids:
            try:
                return 200, self.coordinator.rally_status(batch_ids[0])
            except TideRallyError as exc:
                return 404, {"error": "batch_not_found", "detail": str(exc)}
        states = self.coordinator.gate.list_states(self.coordinator.farm_id)
        return 200, {
            "farm_id": self.coordinator.farm_id,
            "batches": [asdict(state) for state in states],
        }


def make_handler(router: WakeApiRouter) -> type[BaseHTTPRequestHandler]:
    """Bind a WakeApiRouter instance to a BaseHTTPRequestHandler subclass."""

    class _WakeHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, data: Dict[str, Any]) -> None:
            raw = json.dumps(data, sort_keys=True).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            code, payload = router.dispatch("GET", self.path)
            self._send_json(code, payload)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed = json.loads(raw.decode("utf-8")) if raw else {}
                if not isinstance(parsed, dict):
                    self._send_json(400, {"error": "invalid_json", "detail": "JSON body must be an object"})
                    return
            except json.JSONDecodeError as exc:
                self._send_json(400, {"error": "invalid_json", "detail": str(exc)})
                return
            code, payload = router.dispatch("POST", self.path, parsed)
            self._send_json(code, payload)

    return _WakeHandler


def create_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    coordinator: FarmCoordinator | None = None,
) -> Tuple[ThreadingHTTPServer, WakeApiRouter, Callable[[], None]]:
    """Create a ThreadingHTTPServer bound to host:port and return (server, router, cleanup)."""
    coord = coordinator or FarmCoordinator()
    router = WakeApiRouter(coord)
    server = ThreadingHTTPServer((host, port), make_handler(router))

    def cleanup() -> None:
        server.server_close()
        if coordinator is None:
            coord.close()

    return server, router, cleanup
