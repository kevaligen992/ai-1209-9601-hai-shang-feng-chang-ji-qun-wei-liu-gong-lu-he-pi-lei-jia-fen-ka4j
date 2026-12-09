"""Gust anomaly attenuation, bounded exponential trust scoring, and stale-version fencing."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

from offshore_wake_reduce.turbine_shard_sum.contracts import ShardReductionVector
from offshore_wake_reduce.wake_mask_norm.contracts import WakeScaleStats

from .contracts import (
    DriftFenceConfig,
    DriftGuardError,
    GustBatchReport,
    ShardGuardResult,
)


class GustDriftGuardService:
    """Guards batch updates against stale calibration shards and extreme wake gusts."""

    def __init__(self, config: DriftFenceConfig | None = None) -> None:
        self.config = config or DriftFenceConfig()
        self.config.validate()

    def sync_fence(
        self,
        calib_version: str,
        epoch_id: int,
        max_cutoff_ts_ms: int | None = None,
    ) -> None:
        """Synchronize the version fence following calibration promotion or rollback."""
        updated = DriftFenceConfig(
            active_calib_version=calib_version,
            active_epoch_id=epoch_id,
            gust_z_threshold=self.config.gust_z_threshold,
            gust_min_weight=self.config.gust_min_weight,
            extreme_score_clamp=self.config.extreme_score_clamp,
            max_cutoff_ts_ms=max_cutoff_ts_ms,
            strict_version_raise=self.config.strict_version_raise,
        )
        updated.validate()
        self.config = updated

    def _compute_gust_z(
        self,
        vec: ShardReductionVector,
        baseline_stats: WakeScaleStats,
    ) -> float:
        w = vec.weight_sum.value
        if vec.active_count == 0 or w <= 0.0:
            return 0.0
        mean_abs_wind = abs(vec.norm_wind_sum.value) / w
        mean_flux = abs(vec.turbulence_flux_sum.value) / w
        if baseline_stats.empty_bucket:
            return mean_flux
        # Combine wind deviation magnitude and turbulence flux into a bounded gust score.
        spread_scale = 1.0 if baseline_stats.zero_variance_fallback else max(1.0, baseline_stats.std_wind_mps)
        return (mean_abs_wind + 0.5 * mean_flux) / spread_scale

    def evaluate_shard(
        self,
        vec: ShardReductionVector,
        baseline_stats: WakeScaleStats,
        shard_ts_ms: int | None = None,
    ) -> ShardGuardResult:
        """Validate version fence, timestamp cutoff, and gust outlier attenuation for one shard."""
        if vec.calib_version != self.config.active_calib_version:
            if self.config.strict_version_raise:
                raise DriftGuardError(
                    f"stale shard calibration {vec.calib_version} != active {self.config.active_calib_version}"
                )
            return ShardGuardResult(
                shard_id=vec.shard_id,
                accepted=False,
                reason="stale_calibration_version",
                calib_version=vec.calib_version,
                gust_z_score=0.0,
                assigned_scale=0.0,
                is_outlier=False,
            )

        if (
            self.config.max_cutoff_ts_ms is not None
            and shard_ts_ms is not None
            and shard_ts_ms > self.config.max_cutoff_ts_ms
        ):
            return ShardGuardResult(
                shard_id=vec.shard_id,
                accepted=False,
                reason="future_shard_timestamp",
                calib_version=vec.calib_version,
                gust_z_score=0.0,
                assigned_scale=0.0,
                is_outlier=False,
            )

        if vec.active_count == 0 or vec.weight_sum.value <= 0.0:
            return ShardGuardResult(
                shard_id=vec.shard_id,
                accepted=True,
                reason="empty_active_slots",
                calib_version=vec.calib_version,
                gust_z_score=0.0,
                assigned_scale=0.0,
                is_outlier=False,
            )

        gust_z = self._compute_gust_z(vec, baseline_stats)
        if not math.isfinite(gust_z):
            return ShardGuardResult(
                shard_id=vec.shard_id,
                accepted=False,
                reason="non_finite_gust_score",
                calib_version=vec.calib_version,
                gust_z_score=0.0,
                assigned_scale=0.0,
                is_outlier=True,
            )

        if gust_z > self.config.gust_z_threshold:
            excess = gust_z - self.config.gust_z_threshold
            attenuated = max(self.config.gust_min_weight, 1.0 / (1.0 + excess))
            return ShardGuardResult(
                shard_id=vec.shard_id,
                accepted=True,
                reason="gust_outlier_attenuated",
                calib_version=vec.calib_version,
                gust_z_score=gust_z,
                assigned_scale=attenuated,
                is_outlier=True,
            )

        return ShardGuardResult(
            shard_id=vec.shard_id,
            accepted=True,
            reason="nominal",
            calib_version=vec.calib_version,
            gust_z_score=gust_z,
            assigned_scale=1.0,
            is_outlier=False,
        )

    def compute_bounded_trust(self, raw_scores: Dict[str, float]) -> Dict[str, float]:
        """Convert arbitrary-scale shard log-scores into finite normalized trust weights."""
        finite_items = [(k, v) for k, v in sorted(raw_scores.items()) if math.isfinite(v)]
        if not finite_items:
            return {k: 0.0 for k in raw_scores}

        peak = max(v for _, v in finite_items)
        exps: Dict[str, float] = {}
        denom = 0.0
        for k, v in finite_items:
            shifted = max(-self.config.extreme_score_clamp, min(0.0, v - peak))
            val = math.exp(shifted)
            exps[k] = val
            denom += val

        if denom <= 0.0 or not math.isfinite(denom):
            uniform = 1.0 / len(finite_items)
            return {k: (uniform if k in exps else 0.0) for k in raw_scores}

        return {k: (exps[k] / denom if k in exps else 0.0) for k in raw_scores}

    def evaluate_batch(
        self,
        vectors: Sequence[ShardReductionVector],
        baseline_stats: WakeScaleStats,
        shard_timestamps: Dict[str, int] | None = None,
    ) -> GustBatchReport:
        """Evaluate all shards in canonical order, fencing stale versions and gust spikes."""
        ordered = sorted(vectors, key=lambda v: v.shard_id)
        results: List[ShardGuardResult] = []
        scales: Dict[str, float] = {}
        raw_trust_scores: Dict[str, float] = {}
        rejected: List[str] = []
        outliers: List[str] = []

        for vec in ordered:
            ts = shard_timestamps.get(vec.shard_id) if shard_timestamps else None
            res = self.evaluate_shard(vec, baseline_stats, shard_ts_ms=ts)
            results.append(res)
            scales[vec.shard_id] = res.assigned_scale
            if not res.accepted:
                rejected.append(vec.shard_id)
            else:
                if res.is_outlier:
                    outliers.append(vec.shard_id)
                if res.assigned_scale > 0.0:
                    raw_trust_scores[vec.shard_id] = -res.gust_z_score

        normalized_trust = self.compute_bounded_trust(raw_trust_scores)
        for sid in scales:
            normalized_trust.setdefault(sid, 0.0)

        return GustBatchReport(
            active_calib_version=self.config.active_calib_version,
            active_epoch_id=self.config.active_epoch_id,
            shard_results=tuple(results),
            shard_scales=scales,
            normalized_trust=normalized_trust,
            rejected_shards=tuple(rejected),
            outlier_shards=tuple(outliers),
        )
