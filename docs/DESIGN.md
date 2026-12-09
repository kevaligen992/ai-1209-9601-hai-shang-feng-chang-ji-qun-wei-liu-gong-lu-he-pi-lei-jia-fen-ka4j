# Architecture & Design (`offshore_wake_reduce`)

## 1. Layered Subpackage DAG

The system is structured as seven decoupled domain subpackages coordinated by a top-level runtime coordinator and exposed through CLI and standard-library HTTP interfaces:

1. `nacelle_intake`: Frame ingestion, causal timestamp cutoff gating, sentinel/curtailment/padding mask assignment, and deterministic canonical ordering (`timestamp_ms, turbine_id, shard_id, slot_index`).
2. `wake_mask_norm`: Centered shifted-origin first/second moment accumulation over unmasked slots, zero-variance floor guard, and max-shifted bounded exponential wake weighting.
3. `turbine_shard_sum`: Two-component error-free compensated float reduction with canonical key sorting and chunked streaming state (`O(1)` auxiliary memory per turbine key).
4. `yaw_accum_step`: Yaw-misalignment gradient computation on normalized masked frames, compensated batch aggregation, L2 clipping, and calibration-bound weight decay.
5. `gust_drift_guard`: Cross-batch gust z-score attenuation, outlier shard down-weighting, and strict calibration version fencing against stale shards.
6. `farm_ckpt_wal`: SQLite WAL (`PRAGMA journal_mode=WAL`) checkpoint store using `BEGIN IMMEDIATE` transactions, `expected_lock_rev` optimistic locking, `idempotency_key` deduplication, shard retraction, and calibration rollback with accumulator epoch isolation.
7. `power_parity_probe`: Automated cross-topology parity verifier (single vs. micro vs. full vs. shuffled vs. padded) and `tracemalloc` peak allocation scaling probe.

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
power_parity_probe
```

Cross-module communication passes strictly through package `__init__.py`, `contracts.py`, or `service.py` boundaries.

## 3. Version Rollback & Epoch Isolation

When a calibration rule version is promoted or rolled back via `farm_ckpt_wal`:
- `FarmCoordinator` reads the restored `CalibrationRule` and `CheckpointSnapshot` (`epoch_id`, `calib_version`, `param_vec`).
- `WakeMaskNormalizer`, `YawAccumStepper`, and `GustDriftGuard` synchronize their active calibration tags and clear any un-committed partial accumulators belonging to invalidated epochs.
- Subsequent shards carrying a superseded calibration version are fenced prior to reduction or checkpoint mutation.
