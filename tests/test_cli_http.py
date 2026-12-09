"""Unit tests for FarmCoordinator, CLI subcommands, and ThreadingHTTPServer API."""

from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
import urllib.request

from offshore_wake_reduce.cli import main as cli_main
from offshore_wake_reduce.coordinator import FarmCoordinator
from offshore_wake_reduce.http_api import WakeApiRouter, create_server


def _http_sample_payload() -> list[dict[str, object]]:
    return [
        {
            "turbine_id": "WTG-01",
            "shard_id": "shard-01",
            "slot_index": 0,
            "timestamp_ms": 1_700_000_001_000,
            "wind_speed_mps": 9.5,
            "active_power_kw": 1950.0,
            "turbulence_intensity": 0.11,
            "yaw_error_deg": 2.0,
        },
        {
            "turbine_id": "WTG-02",
            "shard_id": "shard-01",
            "slot_index": 1,
            "timestamp_ms": 1_700_000_002_000,
            "wind_speed_mps": 11.5,
            "active_power_kw": 2450.0,
            "turbulence_intensity": 0.14,
            "yaw_error_deg": -1.5,
        },
    ]


class TestCliAndHttpApi(unittest.TestCase):
    def test_router_healthz_routes_and_not_found(self) -> None:
        coord = FarmCoordinator(":memory:")
        try:
            router = WakeApiRouter(coord)
            code, health = router.dispatch("GET", "/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["calib_version"], "cal-v1.0.0")

            code_r, routes = router.dispatch("GET", "/routes")
            self.assertEqual(code_r, 200)
            paths = {r["path"] for r in routes["routes"]}
            self.assertIn("/api/v1/shards/reduce", paths)

            code_404, err = router.dispatch("GET", "/nonexistent")
            self.assertEqual(code_404, 404)
            self.assertEqual(err["error"], "not_found")
        finally:
            coord.close()

    def test_router_reduce_and_lock_conflict(self) -> None:
        coord = FarmCoordinator(":memory:")
        try:
            router = WakeApiRouter(coord)
            code, out = router.dispatch(
                "POST",
                "/api/v1/shards/reduce",
                {
                    "idempotency_key": "http-k1",
                    "shard_id": "http-s1",
                    "expected_lock_rev": 1,
                    "samples": _http_sample_payload(),
                },
            )
            self.assertEqual(code, 200)
            self.assertEqual(out["commit"]["lock_rev"], 2)

            code_conflict, err = router.dispatch(
                "POST",
                "/api/v1/shards/reduce",
                {
                    "idempotency_key": "http-k2",
                    "shard_id": "http-s2",
                    "expected_lock_rev": 1,
                    "samples": _http_sample_payload(),
                },
            )
            self.assertEqual(code_conflict, 409)
            self.assertEqual(err["error"], "optimistic_lock_conflict")
        finally:
            coord.close()

    def test_router_rollback_propagates_across_modules(self) -> None:
        coord = FarmCoordinator(":memory:")
        try:
            router = WakeApiRouter(coord)
            promoted = coord.promote_calibration("cal-v2.1.0", scale_factor=1.08, offset_kw=15.0)
            self.assertEqual(coord.normalizer.config.calib_version, "cal-v2.1.0")
            self.assertEqual(coord.guard.config.active_calib_version, "cal-v2.1.0")

            code, rb = router.dispatch(
                "POST",
                "/api/v1/calibration/rollback",
                {
                    "target_calib_version": "cal-v1.0.0",
                    "expected_lock_rev": promoted.lock_rev,
                },
            )
            self.assertEqual(code, 200)
            self.assertEqual(rb["restored_calib_version"], "cal-v1.0.0")
            self.assertEqual(coord.normalizer.config.calib_version, "cal-v1.0.0")
            self.assertEqual(coord.yaw_svc.config.calib_version, "cal-v1.0.0")
            self.assertEqual(coord.guard.config.active_calib_version, "cal-v1.0.0")
        finally:
            coord.close()

    def test_router_parity_probe_endpoint(self) -> None:
        coord = FarmCoordinator(":memory:")
        try:
            router = WakeApiRouter(coord)
            code, res = router.dispatch("POST", "/api/v1/parity/probe", {"synthetic_count": 10})
            self.assertEqual(code, 200)
            self.assertTrue(res["passed"])
            self.assertTrue(res["padding_zero_verified"])
        finally:
            coord.close()

    def test_ephemeral_port_http_smoke(self) -> None:
        coord = FarmCoordinator(":memory:")
        server, _, cleanup = create_server(host="127.0.0.1", port=0, coordinator=coord)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_port
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3.0) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["status"], "ok")
        finally:
            server.shutdown()
            thread.join(timeout=2.0)
            cleanup()
            coord.close()

    def test_cli_demo_and_bench_commands(self) -> None:
        buf_demo = io.StringIO()
        with contextlib.redirect_stdout(buf_demo):
            rc_demo = cli_main(["demo"])
        self.assertEqual(rc_demo, 0)
        demo_out = json.loads(buf_demo.getvalue())
        self.assertTrue(demo_out["parity"]["passed"])

        buf_bench = io.StringIO()
        with contextlib.redirect_stdout(buf_bench):
            rc_bench = cli_main(["bench", "--items", "240"])
        self.assertEqual(rc_bench, 0)
        bench_out = json.loads(buf_bench.getvalue())
        self.assertTrue(bench_out["memory_probe"]["linear_bounded"])

    def test_cli_fault_replay_command(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["fault-replay"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertTrue(out["idempotent_replay_deduplicated"])
        self.assertTrue(out["optimistic_lock_conflict_caught"])
        self.assertEqual(out["rolled_back_version"], "cal-v1.0.0")


class TestRallyHttpApi(unittest.TestCase):
    @staticmethod
    def _payload(sid: str, slot: int) -> dict[str, object]:
        return {
            "turbine_id": f"WTG-{slot:02d}",
            "shard_id": sid,
            "slot_index": slot,
            "timestamp_ms": 1_700_000_000_000 + slot * 1000,
            "wind_speed_mps": 9.0 + slot,
            "active_power_kw": 1800.0 + slot * 50.0,
            "turbulence_intensity": 0.1,
            "yaw_error_deg": 1.0,
        }

    def test_rally_routes_listed(self) -> None:
        coord = FarmCoordinator(":memory:")
        try:
            router = WakeApiRouter(coord)
            _, routes = router.dispatch("GET", "/routes")
            paths = {r["path"] for r in routes["routes"]}
            self.assertIn("/api/v1/rally/shards", paths)
            self.assertIn("/api/v1/rally/sweep", paths)
            self.assertIn("/api/v1/rally/batches", paths)
        finally:
            coord.close()

    def test_rally_shard_held_then_settled_and_retry_deduped(self) -> None:
        coord = FarmCoordinator(":memory:")
        try:
            router = WakeApiRouter(coord)
            manifest_fields = {
                "batch_id": "http-round",
                "expected_shard_count": 2,
                "settle_lane": "lane-x",
            }
            code, out = router.dispatch(
                "POST",
                "/api/v1/rally/shards",
                {**manifest_fields, "shard_id": "s2", "idempotency_key": "rk2",
                 "samples": [self._payload("s2", 1)]},
            )
            self.assertEqual(code, 200)
            self.assertEqual(out["intake"]["intake_status"], "RECEIVED")
            self.assertFalse(out["intake"]["batch_complete"])

            # Retry the same shard: duplicate, no settlement yet.
            code, dup = router.dispatch(
                "POST",
                "/api/v1/rally/shards",
                {**manifest_fields, "shard_id": "s2", "idempotency_key": "rk2",
                 "samples": [self._payload("s2", 1)]},
            )
            self.assertEqual(code, 200)
            self.assertEqual(dup["intake"]["intake_status"], "DUPLICATE")

            # Missing shard arrives -> settlement.
            code, final = router.dispatch(
                "POST",
                "/api/v1/rally/shards",
                {**manifest_fields, "shard_id": "s1", "idempotency_key": "rk1",
                 "samples": [self._payload("s1", 0)]},
            )
            self.assertEqual(code, 200)
            self.assertEqual(final["settlement"]["status"], "SETTLED")
            self.assertIsNotNone(final["settlement"]["lock_rev"])

            code, sweep = router.dispatch("POST", "/api/v1/rally/sweep", {})
            self.assertEqual(code, 200)
            receipts = {item["batch_id"]: item for item in sweep["sweep"]}
            self.assertIsNotNone(receipts["http-round"]["lock_rev"])

            code, status = router.dispatch(
                "GET", "/api/v1/rally/batches?batch_id=http-round"
            )
            self.assertEqual(code, 200)
            self.assertEqual(status["settlement"]["status"], "SETTLED")

            code, listing = router.dispatch("GET", "/api/v1/rally/batches")
            self.assertEqual(code, 200)
            self.assertTrue(any(b["manifest"]["batch_id"] == "http-round" for b in listing["batches"]))
        finally:
            coord.close()

    def test_rally_sweep_endpoint_and_bad_requests(self) -> None:
        coord = FarmCoordinator(":memory:")
        try:
            router = WakeApiRouter(coord)
            code, out = router.dispatch("POST", "/api/v1/rally/sweep", {})
            self.assertEqual(code, 200)
            self.assertEqual(out["sweep"], [])

            code, err = router.dispatch(
                "POST",
                "/api/v1/rally/shards",
                {"batch_id": "x", "expected_shard_count": 1, "shard_id": "s",
                 "idempotency_key": "k", "samples": []},
            )
            self.assertEqual(code, 400)
            self.assertEqual(err["error"], "invalid_request")

            code, err = router.dispatch(
                "GET", "/api/v1/rally/batches?batch_id=missing"
            )
            self.assertEqual(code, 404)
            self.assertEqual(err["error"], "batch_not_found")
        finally:
            coord.close()

    def test_cli_rally_commands(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["rally-replay"])
        self.assertEqual(rc, 0)
        replay = json.loads(buf.getvalue())
        self.assertTrue(replay["settled_exactly_once"])
        self.assertEqual(replay["max_vs_whole_batch_weight_diff"], 0.0)

        buf_bench = io.StringIO()
        with contextlib.redirect_stdout(buf_bench):
            rc_bench = cli_main(["rally-bench", "--items", "400"])
        self.assertEqual(rc_bench, 0)
        bench = json.loads(buf_bench.getvalue())
        self.assertTrue(bench["within_budget"])
        self.assertLessEqual(bench["elapsed_ratio"], 3.0)
        self.assertLessEqual(bench["peak_memory_ratio"], 3.0)
