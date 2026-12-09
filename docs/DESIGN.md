# Architecture & Design (`offshore_wake_reduce`)

## 1. Layered Subpackage DAG

The system is structured as eight decoupled domain subpackages coordinated by a top-level runtime coordinator and exposed through CLI and standard-library HTTP interfaces:

1. `nacelle_intake`: Frame ingestion, causal timestamp cutoff gating, sentinel/curtailment/padding mask assignment, and deterministic canonical ordering (`timestamp_ms, turbine_id, shard_id, slot_index`).
2. `wake_mask_norm`: Centered shifted-origin first/second moment accumulation over unmasked slots, zero-variance floor guard, and max-shifted bounded exponential wake weighting.
3. `turbine_shard_sum`: Two-component error-free compensated float reduction with canonical key sorting and chunked streaming state (`O(1)` auxiliary memory per turbine key).
4. `yaw_accum_step`: Yaw-misalignment gradient computation on normalized masked frames, compensated batch aggregation, L2 clipping, and calibration-bound weight decay.
5. `gust_drift_guard`: Cross-batch gust z-score attenuation, outlier shard down-weighting, and strict calibration version fencing against stale shards.
6. `farm_ckpt_wal`: SQLite WAL (`PRAGMA journal_mode=WAL`) checkpoint store using `BEGIN IMMEDIATE` transactions, `expected_lock_rev` optimistic locking, `idempotency_key` deduplication, shard retraction, and calibration rollback with accumulator epoch isolation.
7. `power_parity_probe`: Automated cross-topology parity verifier (single vs. micro vs. full vs. shuffled vs. padded) and `tracemalloc` peak allocation scaling probe.
8. `tide_rally_gate`: Durable shard assembly and batch-barrier adjudication. Partial reporting rounds are held out of the checkpoint ledger until every declared shard arrives (out-of-order safe); complete, unblocked rounds are reduced as one whole batch and reconciled with a single deterministic settlement record.

## 2. Cross-Module Dependency Direction

```
nacelle_intake
   ^
wake_mask_norm
   ^
turbine_shard_sum
   ^
yaw_accum_step
   ^
gust_drift_guard
   ^
farm_ckpt_wal
   ^
tide_rally_gate
   ^
power_parity_probe
```

Cross-module communication passes strictly through package `__init__.py`, `contracts.py`, or `service.py` boundaries.

### 2.1 Rally Barrier Settlement Flow

```
shard submit -> rally_shards (durable, hash-deduped)
                     |
        rally_batches status = WAITING  (no checkpoint mutation)
                     |
single-batch verdict -> incomplete?           -> stay WAITING (missing-shard blockers)
                      \-> dependency unsettled? -> stay WAITING (dependency blockers)
                      \-> stale calibration?    -> hard fence on submit; sweep downgrades to
                                                   WAITING + fence blocker (other lanes keep settling)
                      \-> complete & unblocked? -> whole-batch _compute_pipeline
                                                    -> farm_ckpt_wal commit (key rally-settle:{farm}:{batch})
                                                    -> rally_settlement_log (one audit row)
                                                    -> rally_batches status = SETTLED

explicit /rally/sweep -> adjudicated_sweep adds per-lane round_seq head-of-line blocking
                        across every open batch and retries settlements after a restart
```

Key correctness properties:

- **One pipeline, two entry points.** `FarmCoordinator.process_and_commit` (whole batch) and `FarmCoordinator._settle_one_batch` (assembled rally round) share the pure `_compute_pipeline` method and the same checkpoint snapshot, so identical telemetry yields bit-identical weights and reconciliation records.
- **Durable dedup before accounting.** Shard payloads are canonicalized (`json.dumps(..., sort_keys=True)`) and SHA-256 hashed. Retries after a restart compare hashes; an identical retry only bumps `duplicate_attempts`, so the ledger and shard tables never gain rows.
- **Crash window safety.** The settlement WAL key is derived from the batch identity, not a random token. If the process dies after the WAL commit but before the barrier audit insert, the retry first finds no settlement row, re-issues the same idempotent WAL commit (which returns the cached receipt), and then writes the audit row once.
- **Independent connections, shared file.** `TideRallyStore` opens its own SQLite connection to the same WAL-mode file as `FarmCkptWalStore`. Transactions never span both connections, eliminating cross-connection write deadlocks; an in-process `RLock` serializes sweeps per coordinator.

## 3. Version Rollback & Epoch Isolation

When a calibration rule version is promoted or rolled back via `farm_ckpt_wal`:
- `FarmCoordinator` reads the restored `CalibrationRule` and `CheckpointSnapshot` (`epoch_id`, `calib_version`, `param_vec`).
- `WakeMaskNormalizer`, `YawAccumStepper`, and `GustDriftGuard` synchronize their active calibration tags and clear any un-committed partial accumulators belonging to invalidated epochs.
- Subsequent shards carrying a superseded calibration version are fenced prior to reduction or checkpoint mutation.
