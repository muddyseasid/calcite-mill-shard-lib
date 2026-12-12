"""Powder agglomeration drift monitor, shifted softmax weights, and wheel quarantine."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
import hashlib
import json
import math

from calcite_mill_shard.agglom_drift_fence.contracts import (
    AgglomDriftReport,
    ChannelDriftStatus,
    DriftVersionFenceError,
)
from calcite_mill_shard.grinder_shard_fold.contracts import FoldBatchResult

DECIMAL_PREC = 34
QUANT = Decimal("0.000000000001")
ZERO = Decimal("0")
ONE = Decimal("1")
TWO = Decimal("2")
MAD_CONSISTENCY = Decimal("1.4826")
EXP_UNDERFLOW_FLOOR = Decimal("-700")


def _quant(value: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = max(DECIMAL_PREC, abs(value.adjusted()) + 18) if value.is_finite() else DECIMAL_PREC
        q = value.quantize(QUANT, rounding=ROUND_HALF_EVEN)
        return ZERO if q == ZERO else q


def _decimal_median(values: Sequence[Decimal]) -> Decimal:
    if not values:
        return ZERO
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        return (ordered[mid - 1] + ordered[mid]) / TWO


class AgglomDriftFenceService:
    """Monitors cross-batch D97 agglomeration drift and quarantines outlier wheels."""

    def __init__(
        self,
        default_baseline_d97_um: Decimal = Decimal("10.0"),
        temperature: Decimal = Decimal("1.0"),
        quarantine_z_threshold: Decimal = Decimal("3.2"),
        drift_alert_threshold: Decimal = Decimal("0.45"),
        initial_version: int = 0,
    ) -> None:
        if temperature <= ZERO:
            raise ValueError("temperature must be strictly positive")
        self._default_baseline = default_baseline_d97_um
        self._temperature = temperature
        self._quarantine_z = quarantine_z_threshold
        self._alert_threshold = drift_alert_threshold
        self._active_version = initial_version
        self._baseline_by_version: dict[int, Decimal] = {
            initial_version: default_baseline_d97_um
        }
        self._quarantined_by_version: dict[int, tuple[str, ...]] = {
            initial_version: ()
        }

    @property
    def active_version(self) -> int:
        return self._active_version

    @property
    def current_baseline_d97(self) -> Decimal:
        return self._baseline_by_version.get(
            self._active_version, self._default_baseline
        )

    def shifted_softmax(
        self,
        scores: Mapping[str, Decimal],
        temperature: Decimal | None = None,
    ) -> dict[str, Decimal]:
        """Compute overflow- and underflow-safe shifted softmax weights."""
        if not scores:
            return {}
        temp = temperature if temperature is not None else self._temperature
        if temp <= ZERO:
            raise ValueError("temperature must be strictly positive")

        keys = sorted(scores.keys())
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            max_score = max(scores[k] for k in keys)
            exp_vals: dict[str, Decimal] = {}
            denom = ZERO
            for key in keys:
                shifted = (scores[key] - max_score) / temp
                if shifted < EXP_UNDERFLOW_FLOOR:
                    e_val = ZERO
                else:
                    e_val = Decimal(str(math.exp(float(shifted))))
                exp_vals[key] = e_val
                denom += e_val

            if denom <= ZERO:
                uniform = _quant(ONE / Decimal(len(keys)))
                return {k: uniform for k in keys}

            weights = {k: _quant(exp_vals[k] / denom) for k in keys}
            return weights

    def evaluate_fold(
        self,
        fold_result: FoldBatchResult,
        version_id: int,
        baseline_override: Decimal | None = None,
    ) -> AgglomDriftReport:
        """Assess per-channel agglomeration drift and quarantine outlier wheels."""
        if version_id < self._active_version:
            raise DriftVersionFenceError(
                f"stale drift version={version_id}, active_version={self._active_version}"
            )

        baseline = (
            baseline_override
            if baseline_override is not None
            else self.current_baseline_d97
        )
        channels = fold_result.channel_summaries
        if not channels:
            empty_digest = self._hash_report(version_id, baseline, {}, ZERO, False)
            self._active_version = version_id
            self._baseline_by_version[version_id] = baseline
            self._quarantined_by_version[version_id] = ()
            return AgglomDriftReport(
                version_id=version_id,
                baseline_d97_um=_quant(baseline),
                channel_statuses={},
                healthy_channels=(),
                quarantined_channels=(),
                weighted_d97_um=ZERO,
                max_drift_score=ZERO,
                alert_triggered=False,
                report_digest=empty_digest,
            )

        sorted_chs = sorted(channels.keys())
        d97_map = {ch: channels[ch].moments["d97_um"].mean for ch in sorted_chs}
        span_map = {ch: channels[ch].moments["span_um"].mean for ch in sorted_chs}

        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            denom_base = baseline if baseline > ONE else ONE
            drift_scores: dict[str, Decimal] = {}
            for ch in sorted_chs:
                rel_d97 = abs(d97_map[ch] - baseline) / denom_base
                span_pen = max(ZERO, span_map[ch] - baseline * Decimal("0.8")) / denom_base
                drift_scores[ch] = rel_d97 + span_pen * Decimal("0.25")

            d97_vals = [d97_map[ch] for ch in sorted_chs]
            med_d97 = _decimal_median(d97_vals)
            abs_devs = [abs(v - med_d97) for v in d97_vals]
            mad = _decimal_median(abs_devs)
            scale = mad * MAD_CONSISTENCY

            quarantined_flags: dict[str, tuple[bool, Decimal, str]] = {}
            for ch in sorted_chs:
                if scale > ZERO:
                    robust_z = abs(d97_map[ch] - med_d97) / scale
                else:
                    robust_z = abs(d97_map[ch] - med_d97) / max(Decimal("0.25"), denom_base * Decimal("0.1"))

                if robust_z > self._quarantine_z or drift_scores[ch] > Decimal("1.5"):
                    quarantined_flags[ch] = (
                        True,
                        robust_z,
                        f"outlier agglomeration spike (z={_quant(robust_z)})",
                    )
                else:
                    quarantined_flags[ch] = (False, robust_z, "healthy")

            healthy_chs = tuple(ch for ch in sorted_chs if not quarantined_flags[ch][0])
            quarantined_chs = tuple(ch for ch in sorted_chs if quarantined_flags[ch][0])

            # Higher stability (lower drift) receives larger softmax weight.
            healthy_logits = {ch: -drift_scores[ch] for ch in healthy_chs}
            healthy_weights = self.shifted_softmax(healthy_logits)

            weighted_d97 = ZERO
            for ch in healthy_chs:
                weighted_d97 += healthy_weights[ch] * d97_map[ch]

            statuses: dict[str, ChannelDriftStatus] = {}
            for ch in sorted_chs:
                is_q, r_z, reason = quarantined_flags[ch]
                statuses[ch] = ChannelDriftStatus(
                    wheel_ch=ch,
                    sample_count=channels[ch].sample_count,
                    d97_mean=_quant(d97_map[ch]),
                    span_mean=_quant(span_map[ch]),
                    drift_score=_quant(drift_scores[ch]),
                    robust_z=_quant(r_z),
                    softmax_weight=ZERO if is_q else healthy_weights[ch],
                    quarantined=is_q,
                    reason=reason,
                )

            max_healthy_drift = (
                max(drift_scores[ch] for ch in healthy_chs)
                if healthy_chs
                else max(drift_scores.values())
            )
            alert_triggered = (
                max_healthy_drift >= self._alert_threshold or len(quarantined_chs) > 0
            )
            next_baseline = weighted_d97 if healthy_chs else baseline

        self._active_version = version_id
        self._baseline_by_version[version_id] = _quant(next_baseline)
        self._quarantined_by_version[version_id] = quarantined_chs
        report_digest = self._hash_report(
            version_id, baseline, statuses, weighted_d97, alert_triggered
        )

        return AgglomDriftReport(
            version_id=version_id,
            baseline_d97_um=_quant(baseline),
            channel_statuses=statuses,
            healthy_channels=healthy_chs,
            quarantined_channels=quarantined_chs,
            weighted_d97_um=_quant(weighted_d97),
            max_drift_score=_quant(max_healthy_drift),
            alert_triggered=alert_triggered,
            report_digest=report_digest,
        )

    def reset_to_version(self, target_version: int) -> None:
        """Clear drift baselines and quarantine history beyond target_version."""
        stale = [v for v in self._baseline_by_version if v > target_version]
        for v in stale:
            del self._baseline_by_version[v]
            self._quarantined_by_version.pop(v, None)
        self._active_version = target_version
        if target_version not in self._baseline_by_version:
            self._baseline_by_version[target_version] = self._default_baseline
            self._quarantined_by_version[target_version] = ()

    @staticmethod
    def _hash_report(
        version_id: int,
        baseline: Decimal,
        statuses: dict[str, ChannelDriftStatus],
        weighted_d97: Decimal,
        alert: bool,
    ) -> str:
        payload = {
            "v": version_id,
            "baseline": str(_quant(baseline)),
            "weighted_d97": str(_quant(weighted_d97)),
            "alert": alert,
            "channels": {
                ch: {
                    "w": str(statuses[ch].softmax_weight),
                    "q": statuses[ch].quarantined,
                    "d": str(statuses[ch].drift_score),
                }
                for ch in sorted(statuses)
            },
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()
