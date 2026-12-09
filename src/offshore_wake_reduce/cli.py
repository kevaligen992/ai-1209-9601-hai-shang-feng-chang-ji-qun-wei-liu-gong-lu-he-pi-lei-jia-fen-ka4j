"""Command-line interface for demo, benchmark, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Sequence

from offshore_wake_reduce.coordinator import FarmCoordinator
from offshore_wake_reduce.http_api import create_server


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="offshore-wake-reduce",
        description="Offshore wind-farm SCADA wake reduction and checkpoint engine",
    )
    parser.add_argument(
        "--db-path",
        default=os.environ.get("WAKE_REDUCE_DB_PATH", ":memory:"),
        help="SQLite WAL checkpoint path (default: :memory: or WAKE_REDUCE_DB_PATH)",
    )
    parser.add_argument(
        "--config-path",
        default=os.environ.get("WAKE_REDUCE_CONFIG_PATH"),
        help="Optional path to defaults.json",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run a deterministic SCADA batch reduction and parity check")

    bench_p = sub.add_parser("bench", help="Run O(N) memory scaling and parity benchmark")
    bench_p.add_argument("--items", type=int, default=400, help="Number of streaming slots to probe")

    sub.add_parser("fault-replay", help="Replay lock conflict, idempotency, retraction, and rollback")

    rally_p = sub.add_parser("rally-replay", help="Replay out-of-order shard assembly, restart retries, and batch adjudication")
    rally_p.add_argument("--shards", type=int, default=4, help="Shards per reporting round")
    rally_p.add_argument("--items-per-shard", type=int, default=6, help="Telemetry slots per shard")

    budget_p = sub.add_parser("rally-bench", help="Measure shard-rally vs whole-batch time and peak memory (3x budget)")
    budget_p.add_argument("--items", type=int, default=400, help="Total telemetry slots")
    budget_p.add_argument("--shards", type=int, default=8, help="Shard count for the rally round")

    serve_p = sub.add_parser("serve", help="Start the ThreadingHTTPServer API")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    args = parser.parse_args(raw_argv)

    explicit_db = any(tok == "--db-path" or tok.startswith("--db-path=") for tok in raw_argv)
    if args.command in ("demo", "fault-replay") and not explicit_db:
        with tempfile.TemporaryDirectory() as tmp_dir:
            iso_coord = FarmCoordinator(
                db_path=str(Path(tmp_dir) / "cli_wal.sqlite"),
                config_path=args.config_path,
            )
            try:
                if args.command == "demo":
                    result = iso_coord.run_demo_cycle()
                    print(json.dumps(result, indent=2, sort_keys=True))
                    return 0 if result["parity"]["passed"] else 1
                result = iso_coord.run_fault_replay()
                print(json.dumps(result, indent=2, sort_keys=True))
                return 0 if (
                    result["idempotent_replay_deduplicated"]
                    and result["optimistic_lock_conflict_caught"]
                    and result["rolled_back_version"] == "cal-v1.0.0"
                ) else 1
            finally:
                iso_coord.close()

    coord = FarmCoordinator(db_path=args.db_path, config_path=args.config_path)
    try:
        if args.command == "demo":
            result = coord.run_demo_cycle()
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0 if result["parity"]["passed"] else 1

        if args.command == "bench":
            if args.items <= 0:
                print(json.dumps({"error": "items must be positive"}))
                return 2
            result = coord.run_bench(items=args.items)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0 if result["parity_passed"] and result["memory_probe"]["linear_bounded"] else 1

        if args.command == "fault-replay":
            result = coord.run_fault_replay()
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0 if (
                result["idempotent_replay_deduplicated"]
                and result["optimistic_lock_conflict_caught"]
                and result["rolled_back_version"] == "cal-v1.0.0"
            ) else 1

        if args.command == "rally-replay":
            result = coord.run_rally_replay(shard_count=args.shards, items_per_shard=args.items_per_shard)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0 if all(
                (
                    result["held_out_of_ledger_until_complete"],
                    result["retry_deduplicated"],
                    result["retry_created_no_new_shard_row"],
                    result["settled_exactly_once"],
                    result["max_vs_whole_batch_weight_diff"] <= 1e-11,
                    result["independent_batch_settled"],
                    result["blocked_batch_held"],
                )
            ) else 1

        if args.command == "rally-bench":
            if args.items <= 0 or args.shards <= 0:
                print(json.dumps({"error": "items and shards must be positive"}))
                return 2
            result = coord.run_rally_budget_bench(items=args.items, shard_count=args.shards)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0 if result["within_budget"] else 1

        if args.command == "serve":
            server, _, cleanup = create_server(host=args.host, port=args.port, coordinator=coord)
            try:
                print(
                    json.dumps(
                        {
                            "event": "listening",
                            "host": args.host,
                            "port": server.server_port,
                            "farm_id": coord.farm_id,
                        }
                    ),
                    flush=True,
                )
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                cleanup()
            return 0

        parser.print_help()
        return 2
    finally:
        coord.close()


if __name__ == "__main__":
    sys.exit(main())
