"""Data contracts for agglomeration drift fencing and channel weighting."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


class DriftVersionFenceError(RuntimeError):
    """Raised when drift evaluation receives a stale classifier version."""


@dataclass(frozen=True)
class ChannelDriftStatus:
    """Per-wheel agglomeration drift assessment and normalized channel weight."""

    wheel_ch: str
    sample_count: int
    d97_mean: Decimal
    span_mean: Decimal
    drift_score: Decimal
    robust_z: Decimal
    softmax_weight: Decimal
    quarantined: bool
    reason: str


@dataclass(frozen=True)
class AgglomDriftReport:
    """Batch-level agglomeration drift summary with outlier quarantine results."""

    version_id: int
    baseline_d97_um: Decimal
    channel_statuses: dict[str, ChannelDriftStatus]
    healthy_channels: tuple[str, ...]
    quarantined_channels: tuple[str, ...]
    weighted_d97_um: Decimal
    max_drift_score: Decimal
    alert_triggered: bool
    report_digest: str
