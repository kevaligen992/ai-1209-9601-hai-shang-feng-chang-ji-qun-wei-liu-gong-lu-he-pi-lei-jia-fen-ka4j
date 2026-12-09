> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Offshore Wake Reduce (`offshore_wake_reduce`)

Deterministic SCADA power batch reduction, masked wake-turbulence scaling, and calibration version checkpointing for offshore multi-turbine arrays. Implemented strictly with the Python 3.11 standard library.

## Quick Start (Local Pure Python 3.11)

Zero third-party dependencies — run directly with Python 3.11 standard library:

```bash
# 1. Run full sub-second unit test suite
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src pytest -q

# 2. Probe CLI pipelines and benchmarks directly
PYTHONPATH=src python3 -m offshore_wake_reduce.cli demo
PYTHONPATH=src python3 -m offshore_wake_reduce.cli bench --items 400
PYTHONPATH=src python3 -m offshore_wake_reduce.cli fault-replay
PYTHONPATH=src python3 -m offshore_wake_reduce.cli rally-replay
PYTHONPATH=src python3 -m offshore_wake_reduce.cli rally-bench --items 400

# 3. Start local stdlib HTTP API server
PYTHONPATH=src python3 -m offshore_wake_reduce.cli serve --host 0.0.0.0 --port 8000
```

## Capabilities

- **SCADA Shard Intake (`nacelle_intake`)**: Canonical sorting, causal watermark gating, curtailed/offline/padding slot masking, and deterministic micro-batch slicing.
- **Wake Mask Normalization (`wake_mask_norm`)**: Centered shifted-origin variance estimation, sentinel zeroing, zero-variance guard, and bounded exponential wake weighting.
- **Turbine Shard Summation (`turbine_shard_sum`)**: Order-invariant two-component compensated float summation and multi-shard partial-sum reduction.
- **Yaw Gradient Accumulation (`yaw_accum_step`)**: Micro-batch yaw-misalignment gradient accumulation with norm clipping, weight decay, and exact shard equivalence.
- **Gust Drift Guard (`gust_drift_guard`)**: Cross-batch gust anomaly attenuation, max-shifted confidence weighting, and stale calibration version fencing.
- **Farm Checkpoint WAL (`farm_ckpt_wal`)**: SQLite WAL ledger (`PRAGMA journal_mode=WAL`) with `BEGIN IMMEDIATE` optimistic lock revisioning, idempotency deduplication, late-shard retraction, and version rollback isolation.
- **Tide Rally Gate (`tide_rally_gate`)**: Durable out-of-order shard assembly with SHA-256 payload-hash deduplication, per-lane/dependency batch-barrier adjudication, and whole-batch settlement that is numerically identical to a one-shot full-batch submission. Partial rounds never post weights; restarted retries add no ledger rows; complete independent batches settle while blocked rounds wait. At 400 telemetry slots the rally path stays within 3x the whole-batch elapsed time and peak memory.
- **Power Parity Probe (`power_parity_probe`)**: Single-item vs. micro-batch vs. full-batch vs. shuffled vs. padded equivalence verification and `tracemalloc` linear-memory probe.

## HTTP API Endpoints

- `GET /healthz` — Service readiness, active calibration version, and lock revision.
- `GET /routes` — Registered endpoint catalog.
- `POST /api/v1/shards/reduce` — Run masked reduction, drift guard, and optimistic WAL commit.
- `POST /api/v1/calibration/rollback` — Roll back active calibration version and isolate stale accumulators.
- `POST /api/v1/parity/probe` — Execute multi-topology batch parity and padding-isolation check.
- `POST /api/v1/rally/shards` — Durably accept one shard into a reporting round and sweep batch barriers.
- `POST /api/v1/rally/sweep` — Re-adjudicate all rounds, settling complete unblocked batches.
- `GET /api/v1/rally/batches[?batch_id=...]` — List durable assembly/settlement state (or one round).

### Rally shard payload

```json
{
  "batch_id": "round-2026-12-09-01",
  "expected_shard_count": 4,
  "expected_shard_ids": ["s0", "s1", "s2", "s3"],
  "round_seq": 0,
  "settle_lane": "NORTH-ARRAY-04",
  "depends_on_batch_ids": [],
  "shard_id": "s2",
  "idempotency_key": "round-01:s2",
  "samples": [ { "turbine_id": "WTG-01", "timestamp_ms": 1700000001000, "...": "..." } ]
}
```

The response marks the shard `RECEIVED`/`DUPLICATE` and returns the barrier sweep; a round only appears with a `lock_rev` once it is fully assembled and settled as one whole batch.

## Optional Docker Compose Deployment

Single `app` service container (no external databases or message brokers; maps host `18360` -> `8000`):

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18360/healthz
docker compose down --remove-orphans -v
```
