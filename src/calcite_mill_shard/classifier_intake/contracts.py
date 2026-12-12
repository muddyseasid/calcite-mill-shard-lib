"""Data contracts for vertical roller mill classifier telemetry intake."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from enum import Enum


class FrameRejectionReason(str, Enum):
    """Reason codes for frames filtered during classifier intake."""

    FUTURE_TIMESTAMP = "future_timestamp"
    PRE_WINDOW_TIMESTAMP = "pre_window_timestamp"
    NON_FINITE_VALUE = "non_finite_value"
    OUT_OF_RANGE = "out_of_range"
    BYPASS_MASKED = "bypass_masked"
    PADDED_SENTINEL = "padded_sentinel"
    MALFORMED_KEY = "malformed_key"
    DUPLICATE_KEY = "duplicate_key"
    CALIBRATION_VERSION_MIX = "calibration_version_mix"
    MALFORMED_CALIBRATION_VERSION = "malformed_calibration_version"


@dataclass(frozen=True)
class MillTelemetryFrame:
    """Validated single reading from a vertical mill classifier wheel channel."""

    mill_line: str
    wheel_ch: str
    laser_seq: int
    event_ts_ms: int
    rotor_rpm: Decimal
    grinding_pressure_mpa: Decimal
    air_sweep_m3h: Decimal
    feed_moisture_pct: Decimal
    d50_um: Decimal
    d97_um: Decimal
    is_bypass: bool = False
    is_padded: bool = False
    calibration_version: str = "legacy-v1"

    @property
    def canonical_key(self) -> tuple[str, str, int]:
        """Deterministic sort and shard key independent of arrival order."""
        return (self.mill_line, self.wheel_ch, self.laser_seq)

    @property
    def span_um(self) -> Decimal:
        """Absolute D97-to-D50 micron span width."""
        return self.d97_um - self.d50_um


@dataclass(frozen=True)
class IntakeWindowPolicy:
    """Causal window bounds, physical guardrails, and sharding configuration."""

    cutoff_ts_ms: int
    window_start_ts_ms: int = 0
    shard_count: int = 4
    max_rotor_rpm: Decimal = Decimal("1200")
    max_pressure_mpa: Decimal = Decimal("12")
    max_air_sweep_m3h: Decimal = Decimal("95000")
    max_moisture_pct: Decimal = Decimal("25")
    enforce_upper_bounds: bool = True
    expected_calibration_version: str | None = None
    strict_version_pin: bool = False


@dataclass(frozen=True)
class RejectedFrameRecord:
    """Audit record for a single filtered or masked telemetry frame."""

    raw_key: str
    reason: FrameRejectionReason
    detail: str


@dataclass(frozen=True)
class ShardPartition:
    """Deterministic shard bucket holding canonically ordered telemetry frames."""

    shard_id: int
    frames: tuple[MillTelemetryFrame, ...]


@dataclass(frozen=True)
class IntakeBatchResult:
    """Outcome of causal intake validation and deterministic sharding."""

    accepted: tuple[MillTelemetryFrame, ...]
    rejected: tuple[RejectedFrameRecord, ...]
    shards: tuple[ShardPartition, ...]
    masked_count: int
    future_cutoff_count: int
    non_finite_count: int
    duplicate_key_count: int
    calibration_version: str
    version_mix_count: int = 0

    @property
    def version_pin_held(self) -> bool:
        """True when every accepted frame belongs to a single calibration version."""
        return self.version_mix_count == 0
