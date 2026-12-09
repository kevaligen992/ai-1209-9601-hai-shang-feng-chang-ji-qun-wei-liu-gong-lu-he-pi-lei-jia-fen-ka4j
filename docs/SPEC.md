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

## 2. Numerical Equivalence Invariants

1. **Topology & Permutation Invariance**: Single-item (`bs=1`), micro-batch (`bs=k`), full-batch (`bs=N`), arbitrary sample shuffling, and multi-shard tree reduction produce identical reduced power totals and updated yaw parameters within `1e-11`.
2. **Offset Cancellation Immunity**: Variance and second-order moments remain stable under baseline power offsets up to `1e11`.
3. **Bounded Exponential Confidence**: Wake turbulence weights remain finite and normalized (`sum == 1.0` over active slots, `0.0` on masked slots) for extreme scores (`[-5000.0, +5000.0]`).
4. **Zero-Variance & Empty-Bucket Safety**: Constant-value buckets and all-masked frames yield exact `0.0` normalized features without division-by-zero or `NaN`.
5. **Optimistic Concurrency & Retraction**: Stale `expected_lock_rev` triggers rejection; duplicate `idempotency_key` returns cached commit receipt; retracting a committed shard reverses its exact residual contribution.
