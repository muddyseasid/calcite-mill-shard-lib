"""Data contracts for midrange-anchored micron span normalization."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

FEATURE_NAMES: tuple[str, ...] = (
    "d50_um",
    "d97_um",
    "span_um",
    "rotor_rpm",
    "grinding_pressure_mpa",
    "air_sweep_m3h",
    "feed_moisture_pct",
)


@dataclass(frozen=True)
class ChannelFeatureStats:
    """Midrange-anchored exact descriptive statistics for one feature channel."""

    feature_name: str
    sample_count: int
    midrange_anchor: Decimal
    mean: Decimal
    variance: Decimal
    std_dev: Decimal
    min_value: Decimal
    max_value: Decimal
    constant_channel: bool
    empty_channel: bool


@dataclass(frozen=True)
class NormalizedFrameVector:
    """Standardized feature vector for a single classifier telemetry frame."""

    canonical_key: tuple[str, str, int]
    mill_line: str
    wheel_ch: str
    laser_seq: int
    z_scores: dict[str, Decimal]
    raw_d50_um: Decimal
    raw_d97_um: Decimal


@dataclass(frozen=True)
class ChannelNormProfile:
    """Per-wheel-channel normalization baseline anchored at midrange."""

    wheel_ch: str
    version_id: int
    sample_count: int
    empty_channel: bool
    feature_stats: dict[str, ChannelFeatureStats]
    profile_digest: str


@dataclass(frozen=True)
class NormBatchOutput:
    """Complete normalization result across wheel channels and global pool."""

    version_id: int
    channel_profiles: dict[str, ChannelNormProfile]
    global_stats: dict[str, ChannelFeatureStats]
    normalized_frames: tuple[NormalizedFrameVector, ...]
    norm_digest: str
