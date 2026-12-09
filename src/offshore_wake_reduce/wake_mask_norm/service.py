"""Masked wake feature normalization, centered moment merge, and bounded weighting."""

from __future__ import annotations

import math
from typing import Iterable, List, Sequence, Tuple

from offshore_wake_reduce.nacelle_intake.contracts import MaskedSlotRecord

from .contracts import (
    MomentBucket,
    NormalizedWakeFrame,
    NormalizedWakeSlot,
    WakeNormError,
    WakeScaleConfig,
    WakeScaleStats,
)


def _two_sum_add(total: float, comp: float, value: float) -> Tuple[float, float]:
    """Error-free two-component float accumulation step."""
    candidate = total + value
    if abs(total) >= abs(value):
        residual = (total - candidate) + value
    else:
        residual = (value - candidate) + total
    return candidate, comp + residual


class WakeMaskNormalizer:
    """Computes cancellation-safe wake statistics and bounded confidence weights."""

    def __init__(self, config: WakeScaleConfig | None = None) -> None:
        self.config = config or WakeScaleConfig()
        self.config.validate()

    def apply_calibration(self, config: WakeScaleConfig) -> None:
        config.validate()
        self.config = config

    def empty_bucket(self) -> MomentBucket:
        return MomentBucket(
            calib_version=self.config.calib_version,
            active_count=0,
            weight_sum=0.0,
            weight_comp=0.0,
            power_anchor=0.0,
            power_delta_sum=0.0,
            power_delta_comp=0.0,
            power_m2=0.0,
            power_m2_comp=0.0,
            wind_anchor=0.0,
            wind_delta_sum=0.0,
            wind_delta_comp=0.0,
            wind_m2=0.0,
            wind_m2_comp=0.0,
        )

    def accumulate_bucket(self, records: Iterable[MaskedSlotRecord]) -> MomentBucket:
        """Build a shifted-origin centered moment bucket strictly from unmasked slots."""
        ordered = sorted(records, key=lambda r: r.canonical_key())
        active = [r for r in ordered if not r.is_masked and r.effective_weight > 0.0]
        if not active:
            return self.empty_bucket()

        power_anchor = active[0].active_power_kw * self.config.scale_factor + self.config.offset_kw
        wind_anchor = active[0].wind_speed_mps

        w_sum, w_comp = 0.0, 0.0
        p_dsum, p_dcomp = 0.0, 0.0
        p_m2, p_m2_comp = 0.0, 0.0
        v_dsum, v_dcomp = 0.0, 0.0
        v_m2, v_m2_comp = 0.0, 0.0

        for rec in active:
            w = rec.effective_weight
            p_val = rec.active_power_kw * self.config.scale_factor + self.config.offset_kw
            v_val = rec.wind_speed_mps
            dp = p_val - power_anchor
            dv = v_val - wind_anchor

            prev_w = w_sum + w_comp
            prev_p_mean = (p_dsum + p_dcomp) / prev_w if prev_w > 0.0 else dp
            prev_v_mean = (v_dsum + v_dcomp) / prev_w if prev_w > 0.0 else dv

            w_sum, w_comp = _two_sum_add(w_sum, w_comp, w)
            new_w = w_sum + w_comp

            p_dsum, p_dcomp = _two_sum_add(p_dsum, p_dcomp, w * dp)
            v_dsum, v_dcomp = _two_sum_add(v_dsum, v_dcomp, w * dv)

            new_p_mean = (p_dsum + p_dcomp) / new_w
            new_v_mean = (v_dsum + v_dcomp) / new_w

            if prev_w > 0.0:
                p_m2, p_m2_comp = _two_sum_add(p_m2, p_m2_comp, w * (dp - prev_p_mean) * (dp - new_p_mean))
                v_m2, v_m2_comp = _two_sum_add(v_m2, v_m2_comp, w * (dv - prev_v_mean) * (dv - new_v_mean))

        return MomentBucket(
            calib_version=self.config.calib_version,
            active_count=len(active),
            weight_sum=w_sum,
            weight_comp=w_comp,
            power_anchor=power_anchor,
            power_delta_sum=p_dsum,
            power_delta_comp=p_dcomp,
            power_m2=max(0.0, p_m2 + p_m2_comp),
            power_m2_comp=0.0,
            wind_anchor=wind_anchor,
            wind_delta_sum=v_dsum,
            wind_delta_comp=v_dcomp,
            wind_m2=max(0.0, v_m2 + v_m2_comp),
            wind_m2_comp=0.0,
        )

    def merge_buckets(self, buckets: Sequence[MomentBucket]) -> MomentBucket:
        """Merge partial shifted-origin moment buckets deterministically across shards."""
        non_empty = [b for b in buckets if b.active_count > 0 and (b.weight_sum + b.weight_comp) > 0.0]
        if not non_empty:
            return self.empty_bucket()

        # Re-anchor to the first active bucket's anchor so offset cancellation stays bounded.
        base = non_empty[0]
        for b in non_empty:
            if b.calib_version != base.calib_version:
                raise WakeNormError(
                    f"calibration mismatch across moment buckets: {b.calib_version} vs {base.calib_version}"
                )

        w_sum, w_comp = base.weight_sum, base.weight_comp
        p_dsum, p_dcomp = base.power_delta_sum, base.power_delta_comp
        p_m2, p_m2_comp = base.power_m2, base.power_m2_comp
        v_dsum, v_dcomp = base.wind_delta_sum, base.wind_delta_comp
        v_m2, v_m2_comp = base.wind_m2, base.wind_m2_comp
        count = base.active_count

        for b in non_empty[1:]:
            wa = w_sum + w_comp
            wb = b.weight_sum + b.weight_comp
            p_mean_a = base.power_anchor + (p_dsum + p_dcomp) / wa
            p_mean_b = b.power_anchor + (b.power_delta_sum + b.power_delta_comp) / wb
            v_mean_a = base.wind_anchor + (v_dsum + v_dcomp) / wa
            v_mean_b = b.wind_anchor + (b.wind_delta_sum + b.wind_delta_comp) / wb

            dp_ab = p_mean_b - p_mean_a
            dv_ab = v_mean_b - v_mean_a
            w_ab = wa + wb

            # Translate b's centered delta into base's anchor coordinate frame.
            b_p_rel = (b.power_anchor - base.power_anchor) * wb + (b.power_delta_sum + b.power_delta_comp)
            b_v_rel = (b.wind_anchor - base.wind_anchor) * wb + (b.wind_delta_sum + b.wind_delta_comp)

            w_sum, w_comp = _two_sum_add(w_sum, w_comp, wb)
            p_dsum, p_dcomp = _two_sum_add(p_dsum, p_dcomp, b_p_rel)
            v_dsum, v_dcomp = _two_sum_add(v_dsum, v_dcomp, b_v_rel)

            p_cross = (wa * wb / w_ab) * (dp_ab * dp_ab)
            v_cross = (wa * wb / w_ab) * (dv_ab * dv_ab)
            p_m2, p_m2_comp = _two_sum_add(p_m2, p_m2_comp, b.power_m2 + b.power_m2_comp + p_cross)
            v_m2, v_m2_comp = _two_sum_add(v_m2, v_m2_comp, b.wind_m2 + b.wind_m2_comp + v_cross)
            count += b.active_count

        return MomentBucket(
            calib_version=base.calib_version,
            active_count=count,
            weight_sum=w_sum,
            weight_comp=w_comp,
            power_anchor=base.power_anchor,
            power_delta_sum=p_dsum,
            power_delta_comp=p_dcomp,
            power_m2=max(0.0, p_m2 + p_m2_comp),
            power_m2_comp=0.0,
            wind_anchor=base.wind_anchor,
            wind_delta_sum=v_dsum,
            wind_delta_comp=v_dcomp,
            wind_m2=max(0.0, v_m2 + v_m2_comp),
            wind_m2_comp=0.0,
        )

    def resolve_stats(self, bucket: MomentBucket) -> WakeScaleStats:
        """Convert a merged MomentBucket into normalized mean/variance statistics."""
        total_w = bucket.weight_sum + bucket.weight_comp
        if bucket.active_count == 0 or total_w <= 0.0:
            return WakeScaleStats(
                calib_version=bucket.calib_version,
                active_count=0,
                total_weight=0.0,
                mean_power_kw=0.0,
                var_power_kw=0.0,
                std_power_kw=0.0,
                mean_wind_mps=0.0,
                var_wind_mps=0.0,
                std_wind_mps=0.0,
                zero_variance_fallback=True,
                empty_bucket=True,
            )

        mean_p = bucket.power_anchor + (bucket.power_delta_sum + bucket.power_delta_comp) / total_w
        mean_v = bucket.wind_anchor + (bucket.wind_delta_sum + bucket.wind_delta_comp) / total_w
        var_p = max(0.0, (bucket.power_m2 + bucket.power_m2_comp) / total_w)
        var_v = max(0.0, (bucket.wind_m2 + bucket.wind_m2_comp) / total_w)

        zero_var = var_p <= self.config.min_variance_floor and var_v <= self.config.min_variance_floor
        std_p = math.sqrt(var_p) if var_p > self.config.min_variance_floor else 0.0
        std_v = math.sqrt(var_v) if var_v > self.config.min_variance_floor else 0.0

        return WakeScaleStats(
            calib_version=bucket.calib_version,
            active_count=bucket.active_count,
            total_weight=total_w,
            mean_power_kw=mean_p,
            var_power_kw=var_p,
            std_power_kw=std_p,
            mean_wind_mps=mean_v,
            var_wind_mps=var_v,
            std_wind_mps=std_v,
            zero_variance_fallback=zero_var,
            empty_bucket=False,
        )

    def compute_bounded_confidences(
        self,
        records: Sequence[MaskedSlotRecord],
    ) -> Tuple[List[float], float]:
        """Compute overflow/underflow-safe normalized wake weights over active slots."""
        scores: List[float | None] = []
        max_score: float | None = None
        for rec in records:
            if rec.is_masked or rec.effective_weight <= 0.0:
                scores.append(None)
                continue
            raw = (rec.turbulence_intensity * self.config.turbulence_gain) / self.config.softmax_temp
            scores.append(raw)
            if max_score is None or raw > max_score:
                max_score = raw

        if max_score is None:
            return [0.0 for _ in records], 0.0

        exp_vals: List[float] = []
        denom_sum, denom_comp = 0.0, 0.0
        for rec, sc in zip(records, scores):
            if sc is None:
                exp_vals.append(0.0)
                continue
            shifted = max(-self.config.max_exp_shift_clamp, min(0.0, sc - max_score))
            val = rec.effective_weight * math.exp(shifted)
            exp_vals.append(val)
            denom_sum, denom_comp = _two_sum_add(denom_sum, denom_comp, val)

        denom = denom_sum + denom_comp
        if denom <= 0.0 or not math.isfinite(denom):
            return [0.0 for _ in records], 0.0

        weights = [v / denom if sc is not None else 0.0 for v, sc in zip(exp_vals, scores)]
        norm_sum, norm_comp = 0.0, 0.0
        for w in weights:
            norm_sum, norm_comp = _two_sum_add(norm_sum, norm_comp, w)
        return weights, norm_sum + norm_comp

    def normalize_frame(
        self,
        records: Sequence[MaskedSlotRecord],
        frame_id: str = "frame-0",
        external_stats: WakeScaleStats | None = None,
    ) -> NormalizedWakeFrame:
        """Normalize a sequence of masked records using resolved or pre-merged stats."""
        ordered = sorted(records, key=lambda r: r.canonical_key())
        stats = external_stats or self.resolve_stats(self.accumulate_bucket(ordered))
        confidences, conf_sum = self.compute_bounded_confidences(ordered)

        slots: List[NormalizedWakeSlot] = []
        for rec, conf in zip(ordered, confidences):
            if rec.is_masked or rec.effective_weight <= 0.0 or stats.empty_bucket:
                slots.append(
                    NormalizedWakeSlot(
                        turbine_id=rec.turbine_id,
                        shard_id=rec.shard_id,
                        slot_index=rec.slot_index,
                        timestamp_ms=rec.timestamp_ms,
                        norm_power=0.0,
                        norm_wind=0.0,
                        wake_confidence=0.0,
                        turbulence_intensity=0.0,
                        yaw_error_deg=0.0,
                        effective_weight=0.0,
                        is_masked=True,
                        calib_version=self.config.calib_version,
                    )
                )
                continue

            cal_power = rec.active_power_kw * self.config.scale_factor + self.config.offset_kw
            norm_p = (cal_power - stats.mean_power_kw) / stats.std_power_kw if stats.std_power_kw > 0.0 else 0.0
            norm_v = (rec.wind_speed_mps - stats.mean_wind_mps) / stats.std_wind_mps if stats.std_wind_mps > 0.0 else 0.0
            slots.append(
                NormalizedWakeSlot(
                    turbine_id=rec.turbine_id,
                    shard_id=rec.shard_id,
                    slot_index=rec.slot_index,
                    timestamp_ms=rec.timestamp_ms,
                    norm_power=norm_p,
                    norm_wind=norm_v,
                    wake_confidence=conf,
                    turbulence_intensity=rec.turbulence_intensity,
                    yaw_error_deg=rec.yaw_error_deg,
                    effective_weight=rec.effective_weight,
                    is_masked=False,
                    calib_version=self.config.calib_version,
                )
            )

        return NormalizedWakeFrame(
            frame_id=frame_id,
            calib_version=self.config.calib_version,
            slots=tuple(slots),
            stats=stats,
            confidence_sum=conf_sum,
        )
