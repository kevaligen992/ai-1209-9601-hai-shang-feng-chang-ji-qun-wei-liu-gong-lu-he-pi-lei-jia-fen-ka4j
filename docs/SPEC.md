# Specification (`offshore_wake_reduce`)

## 1. Domain Contracts & Data Structures

### 1.1 SCADA Telemetry Sample (`ScadaSlotSample`)
- `turbine_id: str`: Physical turbine identifier (e.g., `WTG-01`).
- `shard_id: str`: Upstream collection shard key.
- `slot_index: int`: Slot position inside the SCADA frame.
- `timestamp_ms: int`: UTC epoch milliseconds of telemetry capture.
- `wind_speed_mps: float`: Hub-height wind speed (m/s).
- `active_power_kw: float`: Measured electrical active power (kW).
- `turbulence_intensity: float`: Wake turbulence ratio (`ti >= 0.0`).
- `yaw_error_deg: float`: Nacelle yaw misalignment angle (degrees).
- `slot_active: bool`: Whether the turbine is grid-connected and generating.
- `is_padding: bool`: Structural padding marker for fixed-width micro-batches.
- `calib_version: str`: Active power-curve calibration version tag.

### 1.2 Causal Watermark & Slot Masking
- Samples with `timestamp_ms > cutoff_ts_ms` are excluded from the causal batch window to prevent future-window contamination.
- Inactive slots (`slot_active=False`), padded slots (`is_padding=True`), non-finite floats, or sentinel power readings (`active_power_kw <= sentinel_power_kw`) receive `effective_weight = 0.0`.
- All masked slots contribute exact `0.0` to sample counts, means, variances, sums, and yaw gradient steps.

### 1.3 Calibration Version & Checkpoint Ledger
- `calibration_versions` table stores `(calib_version, farm_id, scale_factor, offset_kw, learning_rate, created_ts_ms, is_active)`.
- `checkpoint_state` table tracks `(farm_id, calib_version, lock_rev, step_count, param_vec_json, residual_vec_json, total_active_weight, updated_ts_ms)`.
- `shard_commit_log` table tracks `(idempotency_key, farm_id, shard_id, calib_version, lock_rev, status, delta_vec_json, weight_sum, committed_ts_ms)`.

### 1.4 Shard Rally Batch Barrier (`tide_rally_gate`)
- `rally_batches` table stores each reporting round's declaration `(farm_id, batch_id, expected_shard_count, round_seq, settle_lane, expected_shard_ids_json, depends_on_json, cutoff_ts_ms, status, settled_ts_ms, settlement_idempotency_key)`.
- `rally_shards` table durably stores every received shard `(farm_id, batch_id, shard_id, idempotency_key, payload_json, payload_hash, sample_count, intake_status, duplicate_attempts, first_seen_ts_ms, last_seen_ts_ms)`; `payload_hash` is a canonical SHA-256 over key-sorted JSON.
- `rally_settlement_log` table stores one audit row per settled batch `(farm_id, batch_id, settle_lane, round_seq, shard_count, status, lock_rev, step_count, weights_json, applied_weight, settlement_idempotency_key, shard_commit_log_id, committed_ts_ms)`.
- A batch is **complete** when every expected shard id (or `expected_shard_count` shards) has been received. Partial batches stay `WAITING` and never touch `shard_commit_log`; only a complete batch settles, and it settles exactly once.
- Re-delivery of an already received `(farm_id, batch_id, shard_id)` is matched by `payload_hash`: identical payloads return a `DUPLICATE` receipt and increment `duplicate_attempts` without inserting a row; mutated payloads raise `ShardManifestConflictError`. Redeclaring a batch with conflicting manifest fields raises `BatchManifestConflictError`.
- Settlement adjudication is per **settle lane**: within a lane, rounds settle strictly in `round_seq` order (head-of-line blocking); batches in independent lanes settle independently. A batch whose `depends_on_batch_ids` have not all settled stays `WAITING`, even if its shards are complete.
- A shard carrying a calibration version superseded while its round was open is fenced before reduction; the batch remains `WAITING` with a `stale_calibration_fence` blocker and no ledger row, while other lanes continue to settle.
- The WAL idempotency key of a settlement is deterministic: `rally-settle:{farm_id}:{batch_id}`, so a crash between the WAL commit and the barrier audit insert cannot produce a second ledger row on retry.

## 2. Numerical Equivalence Invariants

1. **Topology & Permutation Invariance**: Single-item (`bs=1`), micro-batch (`bs=k`), full-batch (`bs=N`), arbitrary sample shuffling, and multi-shard tree reduction produce identical reduced power totals and updated yaw parameters within `1e-11`.
2. **Offset Cancellation Immunity**: Variance and second-order moments remain stable under baseline power offsets up to `1e11`.
3. **Bounded Exponential Confidence**: Wake turbulence weights remain finite and normalized (`sum == 1.0` over active slots, `0.0` on masked slots) for extreme scores (`[-5000.0, +5000.0]`).
4. **Zero-Variance & Empty-Bucket Safety**: Constant-value buckets and all-masked frames yield exact `0.0` normalized features without division-by-zero or `NaN`.
5. **Optimistic Concurrency & Retraction**: Stale `expected_lock_rev` triggers rejection; duplicate `idempotency_key` returns cached commit receipt; retracting a committed shard reverses its exact residual contribution.
6. **Shard-Rally / Whole-Batch Equivalence**: A batch assembled from shards arriving out of order and settled through `tide_rally_gate` produces weights, step count, and applied weight identical (within `1e-11`) to submitting the same telemetry as one whole batch from the same starting checkpoint, regardless of arrival order or process restarts between arrivals.
7. **Rally Resource Budget**: At 400 telemetry slots, the end-to-end shard-rally path (durable per-shard intake plus one whole-batch settlement) must not exceed three times the elapsed time or `tracemalloc` peak memory of the same-machine whole-batch path.
