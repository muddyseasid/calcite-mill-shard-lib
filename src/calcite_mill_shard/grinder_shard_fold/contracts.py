"""Data contracts for two-level canonical compensated shard folding."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

FOLD_METRICS: tuple[str, ...] = (
    "d50_um",
    "d97_um",
    "span_um",
    "rotor_rpm",
    "grinding_pressure_mpa",
    "air_sweep_m3h",
    "feed_moisture_pct",
)


@dataclass(frozen=True)
class MetricMomentState:
    """Shift-anchored exact first and second moment accumulator for one metric."""

    metric_name: str
    count: int
    min_val: Decimal
    max_val: Decimal
    anchor: Decimal
    sum_delta: Decimal
    sum_sq_delta: Decimal
    mean: Decimal
    variance: Decimal


@dataclass(frozen=True)
class ChannelFoldSummary:
    """Folded moment summary for a single classifier wheel channel."""

    wheel_ch: str
    sample_count: int
    moments: dict[str, MetricMomentState]
    canonical_keys: tuple[tuple[str, str, int], ...]
    channel_digest: str


@dataclass(frozen=True)
class ShardFoldSummary:
    """Level-1 shard reduction summary across one deterministic shard bucket."""

    shard_id: int
    sample_count: int
    moments: dict[str, MetricMomentState]
    channel_summaries: dict[str, ChannelFoldSummary]
    shard_digest: str


@dataclass(frozen=True)
class FoldBatchResult:
    """Level-2 globally merged fold summary with exact permutation invariance."""

    active_count: int
    shard_count: int
    shard_summaries: tuple[ShardFoldSummary, ...]
    channel_summaries: dict[str, ChannelFoldSummary]
    global_moments: dict[str, MetricMomentState]
    d50_mean: Decimal
    d97_mean: Decimal
    d97_variance: Decimal
    span_mean: Decimal
    retracted_channels: tuple[str, ...]
    fold_digest: str
