"""Multi-topology equivalence verifier and tracemalloc streaming memory probe."""

from __future__ import annotations

import random
import time
import tracemalloc
from typing import Iterable, List, Sequence, Tuple

from offshore_wake_reduce.nacelle_intake.contracts import IntakePolicy, ScadaSlotSample
from offshore_wake_reduce.nacelle_intake.service import NacelleIntakeService
from offshore_wake_reduce.turbine_shard_sum.contracts import ShardReductionVector
from offshore_wake_reduce.turbine_shard_sum.service import TurbineShardReducer
from offshore_wake_reduce.wake_mask_norm.contracts import NormalizedWakeSlot, WakeScaleConfig
from offshore_wake_reduce.wake_mask_norm.service import WakeMaskNormalizer
from offshore_wake_reduce.yaw_accum_step.contracts import YawAccumConfig, YawParamState
from offshore_wake_reduce.yaw_accum_step.service import YawAccumService

from .contracts import (
    MemoryScaleProbeReport,
    ParityComparisonReport,
    ParityProbeConfig,
    ParityProbeError,
    TopologyRunResult,
)


class PowerParityProbeService:
    """Verifies numeric parity across batching topologies and bounded memory scaling."""

    def __init__(self, config: ParityProbeConfig | None = None) -> None:
        self.config = config or ParityProbeConfig()
        self.config.validate()

    def _run_pipeline_for_mode(
        self,
        samples: Sequence[ScadaSlotSample],
        mode: str,
        initial_weights: Tuple[float, float, float, float],
        cutoff_ts_ms: int | None = None,
    ) -> TopologyRunResult:
        work = list(samples)
        if mode == "shuffled":
            rng = random.Random(self.config.shuffle_seed)
            rng.shuffle(work)

        bs = 1 if mode == "single" else (max(1, len(work)) if mode == "full" else self.config.micro_batch_size)
        intake = NacelleIntakeService(
            IntakePolicy(
                calib_version=self.config.calib_version,
                micro_batch_size=bs,
                cutoff_ts_ms=cutoff_ts_ms,
            )
        )
        normalizer = WakeMaskNormalizer(WakeScaleConfig(calib_version=self.config.calib_version))
        reducer = TurbineShardReducer(calib_version=self.config.calib_version)
        yaw_svc = YawAccumService(YawAccumConfig(calib_version=self.config.calib_version, epoch_id=1))
        state = YawParamState(
            calib_version=self.config.calib_version,
            epoch_id=1,
            step_count=0,
            weights=initial_weights,
        )

        records, _ = intake.gate_causal_window(work, cutoff_ts_ms=cutoff_ts_ms)
        if mode == "sharded":
            shard_map = intake.partition_by_shard(records)
            groups = [shard_map[sid] for sid in sorted(shard_map)]
        else:
            slices = intake.build_micro_batches(records, micro_batch_size=bs, cutoff_ts_ms=cutoff_ts_ms)
            groups = [sl.records for sl in slices]

        buckets = [normalizer.accumulate_bucket(grp) for grp in groups]
        merged_bucket = normalizer.merge_buckets(buckets)
        global_stats = normalizer.resolve_stats(merged_bucket)

        shard_vectors: List[ShardReductionVector] = []
        for idx, grp in enumerate(groups):
            frame = normalizer.normalize_frame(grp, frame_id=f"{mode}-{idx}", external_stats=global_stats)
            shard_vectors.append(reducer.reduce_frame(frame, shard_id=f"{mode}-{idx}"))

        merged_vec = reducer.merge_shard_vectors(shard_vectors, merged_shard_id=mode)
        grad_buf = yaw_svc.accumulate_many(shard_vectors, state)
        next_state, _ = yaw_svc.apply_step(state, grad_buf)

        return TopologyRunResult(
            topology_name=mode,
            active_count=merged_vec.active_count,
            masked_count=merged_vec.masked_count,
            total_weight=merged_vec.weight_sum.value,
            reduced_power_sum=merged_vec.norm_power_sum.value,
            reduced_yaw_sum=merged_vec.yaw_torque_sum.value,
            final_weights=next_state.weights,
        )

    def synthesize_padding_samples(self, base_samples: Sequence[ScadaSlotSample]) -> List[ScadaSlotSample]:
        """Inject structural padding, curtailed slots, and sentinel readings."""
        base_ts = min((s.timestamp_ms for s in base_samples), default=1_700_000_000_000)
        return [
            ScadaSlotSample(
                turbine_id="WTG-PAD-01",
                shard_id="shard-pad",
                slot_index=901,
                timestamp_ms=base_ts,
                wind_speed_mps=14.2,
                active_power_kw=2800.0,
                turbulence_intensity=0.22,
                yaw_error_deg=6.0,
                slot_active=True,
                is_padding=True,
                calib_version=self.config.calib_version,
            ),
            ScadaSlotSample(
                turbine_id="WTG-OFF-02",
                shard_id="shard-pad",
                slot_index=902,
                timestamp_ms=base_ts + 500,
                wind_speed_mps=12.0,
                active_power_kw=1500.0,
                turbulence_intensity=0.18,
                yaw_error_deg=-4.5,
                slot_active=False,
                is_padding=False,
                calib_version=self.config.calib_version,
            ),
            ScadaSlotSample(
                turbine_id="WTG-SEN-03",
                shard_id="shard-pad",
                slot_index=903,
                timestamp_ms=base_ts + 1000,
                wind_speed_mps=11.5,
                active_power_kw=-9999.0,
                turbulence_intensity=0.12,
                yaw_error_deg=2.0,
                slot_active=True,
                is_padding=False,
                calib_version=self.config.calib_version,
            ),
        ]

    def verify_parity(
        self,
        samples: Sequence[ScadaSlotSample],
        initial_weights: Tuple[float, float, float, float] = (0.45, 0.30, -0.15, -0.25),
        cutoff_ts_ms: int | None = None,
    ) -> ParityComparisonReport:
        """Compare single, micro, full, shuffled, sharded, and padded pipeline runs."""
        if not samples:
            raise ParityProbeError("samples must not be empty for parity verification")

        runs: List[TopologyRunResult] = []
        for mode in ("single", "micro", "full", "shuffled", "sharded"):
            runs.append(
                self._run_pipeline_for_mode(
                    samples,
                    mode=mode,
                    initial_weights=initial_weights,
                    cutoff_ts_ms=cutoff_ts_ms,
                )
            )

        padded_stream = list(samples) + self.synthesize_padding_samples(samples)
        padded_run = self._run_pipeline_for_mode(
            padded_stream,
            mode="padded",
            initial_weights=initial_weights,
            cutoff_ts_ms=cutoff_ts_ms,
        )
        runs.append(padded_run)

        baseline = runs[0]
        max_power_diff = 0.0
        max_weight_diff = 0.0
        for run in runs[1:]:
            max_power_diff = max(max_power_diff, abs(run.reduced_power_sum - baseline.reduced_power_sum))
            for a, b in zip(run.final_weights, baseline.final_weights):
                max_weight_diff = max(max_weight_diff, abs(a - b))

        padding_zero = (
            padded_run.active_count == baseline.active_count
            and abs(padded_run.total_weight - baseline.total_weight) <= self.config.abs_tol
        )
        passed = (
            max_power_diff <= self.config.abs_tol
            and max_weight_diff <= self.config.abs_tol
            and padding_zero
        )
        return ParityComparisonReport(
            passed=passed,
            baseline_topology=baseline.topology_name,
            max_power_diff=max_power_diff,
            max_weight_diff=max_weight_diff,
            padding_zero_verified=padding_zero,
            runs=tuple(runs),
        )

    def _slot_generator(self, count: int) -> Iterable[NormalizedWakeSlot]:
        for idx in range(count):
            yield NormalizedWakeSlot(
                turbine_id=f"WTG-{idx % 12:02d}",
                shard_id=f"shard-{idx % 4:02d}",
                slot_index=idx % 64,
                timestamp_ms=1_700_000_000_000 + idx * 1000,
                norm_power=math_wave(idx, 0.75),
                norm_wind=math_wave(idx + 3, 0.45),
                wake_confidence=0.1,
                turbulence_intensity=0.08 + (idx % 7) * 0.015,
                yaw_error_deg=((idx % 11) - 5) * 0.8,
                effective_weight=1.0,
                is_masked=False,
                calib_version=self.config.calib_version,
            )

    def probe_linear_memory(self, small_n: int = 200, large_n: int = 1600) -> MemoryScaleProbeReport:
        """Verify streaming reduction peak memory remains bounded as item count scales."""
        if small_n <= 0 or large_n <= small_n:
            raise ParityProbeError("require 0 < small_n < large_n")

        reducer = TurbineShardReducer(calib_version=self.config.calib_version, chunk_size=32)
        t0 = time.perf_counter()

        def measure(n: int) -> int:
            tracemalloc.start()
            try:
                _ = reducer.reduce_slots_streaming(self._slot_generator(n), shard_id=f"bench-{n}")
                _, peak = tracemalloc.get_traced_memory()
                return peak
            finally:
                tracemalloc.stop()

        small_peak = max(1, measure(small_n))
        large_peak = measure(large_n)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        growth_ratio = large_peak / small_peak

        return MemoryScaleProbeReport(
            small_n=small_n,
            large_n=large_n,
            small_peak_bytes=small_peak,
            large_peak_bytes=large_peak,
            growth_ratio=growth_ratio,
            linear_bounded=growth_ratio <= self.config.max_growth_factor,
            elapsed_ms=elapsed_ms,
        )


def math_wave(idx: int, amp: float) -> float:
    return amp * (((idx % 17) - 8) / 8.0)
