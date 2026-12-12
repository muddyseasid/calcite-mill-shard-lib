"""Canonical sorted-key compensated Decimal(prec=34) two-level shard fold."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
import hashlib
import json

from calcite_mill_shard.classifier_intake.contracts import (
    MillTelemetryFrame,
    ShardPartition,
)
from calcite_mill_shard.grinder_shard_fold.contracts import (
    FOLD_METRICS,
    ChannelFoldSummary,
    FoldBatchResult,
    MetricMomentState,
    ShardFoldSummary,
)

DECIMAL_PREC = 34
QUANT = Decimal("0.000000000001")
ZERO = Decimal("0")
TWO = Decimal("2")


def _quant(val: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = max(DECIMAL_PREC, abs(val.adjusted()) + 18) if val.is_finite() else DECIMAL_PREC
        q = val.quantize(QUANT, rounding=ROUND_HALF_EVEN)
        return ZERO if q == ZERO else q


def _compensated_decimal_sum(values: Sequence[Decimal]) -> Decimal:
    """Order-stabilized compensated summation in 34-digit Decimal arithmetic."""
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        total = comp = ZERO
        for val in values:
            nxt = total + val
            comp += ((total - nxt) + val) if abs(total) >= abs(val) else ((val - nxt) + total)
            total = nxt
        return total + comp


def _empty_moment(metric_name: str) -> MetricMomentState:
    return MetricMomentState(metric_name, 0, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO, ZERO)


class GrinderShardFoldService:
    """Two-level compensated Decimal fold invariant to batching and permutation."""

    def fold_frames(self, frames: Iterable[MillTelemetryFrame], shard_id: int = 0) -> ShardFoldSummary:
        """Fold a flat sequence of frames as a single Level-1 shard."""
        ordered = tuple(sorted(frames, key=lambda f: f.canonical_key))
        return self.fold_shard(ShardPartition(shard_id=shard_id, frames=ordered))

    def fold_shard(self, shard: ShardPartition) -> ShardFoldSummary:
        """Level-1 reduction over one shard sorted by canonical key."""
        ordered = tuple(sorted(shard.frames, key=lambda f: f.canonical_key))
        by_channel: dict[str, list[MillTelemetryFrame]] = {}
        for frame in ordered:
            by_channel.setdefault(frame.wheel_ch, []).append(frame)

        channel_summaries: dict[str, ChannelFoldSummary] = {}
        for ch in sorted(by_channel):
            ch_frames = by_channel[ch]
            ch_moments = {m: self._build_moment_state(m, ch_frames) for m in FOLD_METRICS}
            channel_summaries[ch] = ChannelFoldSummary(
                wheel_ch=ch,
                sample_count=len(ch_frames),
                moments=ch_moments,
                canonical_keys=tuple(f.canonical_key for f in ch_frames),
                channel_digest=self._digest_moments(ch, ch_moments),
            )

        shard_moments = {
            m: self.merge_moments(m, [cs.moments[m] for cs in channel_summaries.values()])
            for m in FOLD_METRICS
        }
        return ShardFoldSummary(
            shard_id=shard.shard_id,
            sample_count=len(ordered),
            moments=shard_moments,
            channel_summaries=channel_summaries,
            shard_digest=self._digest_moments(f"shard:{shard.shard_id}", shard_moments),
        )

    def merge_shards(
        self,
        shards: Sequence[ShardFoldSummary],
        retracted_channels: Iterable[str] = (),
    ) -> FoldBatchResult:
        """Level-2 merge combining Level-1 shard summaries in canonical channel order."""
        retracted_set = {ch.strip() for ch in retracted_channels if ch.strip()}
        ordered_shards = tuple(sorted(shards, key=lambda s: s.shard_id))

        channel_buckets: dict[str, list[ChannelFoldSummary]] = {}
        for shard in ordered_shards:
            for ch, summary in shard.channel_summaries.items():
                if ch not in retracted_set:
                    channel_buckets.setdefault(ch, []).append(summary)

        merged_channels: dict[str, ChannelFoldSummary] = {}
        for ch in sorted(channel_buckets):
            parts = channel_buckets[ch]
            ch_moments = {m: self.merge_moments(m, [p.moments[m] for p in parts]) for m in FOLD_METRICS}
            merged_channels[ch] = ChannelFoldSummary(
                wheel_ch=ch,
                sample_count=sum(p.sample_count for p in parts),
                moments=ch_moments,
                canonical_keys=tuple(sorted(k for part in parts for k in part.canonical_keys)),
                channel_digest=self._digest_moments(ch, ch_moments),
            )

        global_moments = {
            m: self.merge_moments(m, [cs.moments[m] for cs in merged_channels.values()])
            for m in FOLD_METRICS
        }
        active_count = sum(cs.sample_count for cs in merged_channels.values())
        return FoldBatchResult(
            active_count=active_count,
            shard_count=len(ordered_shards),
            shard_summaries=ordered_shards,
            channel_summaries=merged_channels,
            global_moments=global_moments,
            d50_mean=global_moments["d50_um"].mean,
            d97_mean=global_moments["d97_um"].mean,
            d97_variance=global_moments["d97_um"].variance,
            span_mean=global_moments["span_um"].mean,
            retracted_channels=tuple(sorted(retracted_set)),
            fold_digest=self._digest_global(active_count, merged_channels, global_moments),
        )

    def retract_channel(self, fold_result: FoldBatchResult, wheel_ch: str) -> FoldBatchResult:
        """Remove a late-retracted wheel channel and recompute exact global moments."""
        next_retracted = set(fold_result.retracted_channels) | {wheel_ch.strip()}
        return self.merge_shards(fold_result.shard_summaries, retracted_channels=next_retracted)

    def merge_moments(
        self, metric_name: str, states: Sequence[MetricMomentState]
    ) -> MetricMomentState:
        """Exact shift-adjusted Level-2 merge of compensated moment states."""
        non_empty = [s for s in states if s.count > 0]
        if not non_empty:
            return _empty_moment(metric_name)

        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            new_min = min(s.min_val for s in non_empty)
            new_max = max(s.max_val for s in non_empty)
            new_anchor = (new_min + new_max) / TWO
            shifted_deltas: list[Decimal] = []
            shifted_sq: list[Decimal] = []
            total_count = 0

            for state in non_empty:
                n_dec = Decimal(state.count)
                shift = state.anchor - new_anchor
                shifted_deltas.append(state.sum_delta + n_dec * shift)
                shifted_sq.append(state.sum_sq_delta + TWO * shift * state.sum_delta + n_dec * shift * shift)
                total_count += state.count

            sum_delta = _compensated_decimal_sum(shifted_deltas)
            sum_sq = _compensated_decimal_sum(shifted_sq)
            total_dec = Decimal(total_count)
            mean_delta = sum_delta / total_dec
            mean_val = new_anchor + mean_delta
            if new_min == new_max or total_count < 2:
                variance_val = ZERO
            else:
                ss = sum_sq - total_dec * mean_delta * mean_delta
                variance_val = ZERO if ss <= ZERO else ss / total_dec

            return MetricMomentState(
                metric_name, total_count, new_min, new_max, new_anchor,
                sum_delta, sum_sq, _quant(mean_val), _quant(variance_val),
            )

    def _build_moment_state(
        self, metric_name: str, frames: Sequence[MillTelemetryFrame]
    ) -> MetricMomentState:
        if not frames:
            return _empty_moment(metric_name)
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            vals = [f.span_um if metric_name == "span_um" else getattr(f, metric_name) for f in frames]
            min_v, max_v = min(vals), max(vals)
            anchor = (min_v + max_v) / TWO
            deltas = [v - anchor for v in vals]
            sum_delta = _compensated_decimal_sum(deltas)
            sum_sq = _compensated_decimal_sum([d * d for d in deltas])
            n_dec = Decimal(len(vals))
            mean_delta = sum_delta / n_dec
            if min_v == max_v or len(vals) < 2:
                variance_val = ZERO
            else:
                ss = sum_sq - n_dec * mean_delta * mean_delta
                variance_val = ZERO if ss <= ZERO else ss / n_dec
            return MetricMomentState(
                metric_name, len(vals), min_v, max_v, anchor,
                sum_delta, sum_sq, _quant(anchor + mean_delta), _quant(variance_val),
            )

    @staticmethod
    def _digest_moments(label: str, moments: dict[str, MetricMomentState]) -> str:
        payload = {
            "label": label,
            "metrics": {
                m: {
                    "n": moments[m].count, "mean": str(moments[m].mean), "var": str(moments[m].variance),
                    "min": str(_quant(moments[m].min_val)), "max": str(_quant(moments[m].max_val)),
                }
                for m in FOLD_METRICS
            },
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    @staticmethod
    def _digest_global(
        active_count: int,
        channels: dict[str, ChannelFoldSummary],
        moments: dict[str, MetricMomentState],
    ) -> str:
        payload = {
            "active_count": active_count,
            "channels": {ch: channels[ch].channel_digest for ch in sorted(channels)},
            "global": {m: {"mean": str(moments[m].mean), "var": str(moments[m].variance)} for m in FOLD_METRICS},
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
