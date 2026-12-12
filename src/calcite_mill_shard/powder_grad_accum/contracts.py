"""Data contracts for D97 particle-distribution gradient accumulation."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


class VersionFenceError(RuntimeError):
    """Raised when a staged gradient or commit targets a stale model version."""


@dataclass(frozen=True)
class ModelWeightVector:
    """Linear regression weight vector predicting vertical mill D97 micron size."""

    w_rpm: Decimal = Decimal("-0.350000000000")
    w_pressure: Decimal = Decimal("-0.420000000000")
    w_airsweep: Decimal = Decimal("0.280000000000")
    w_moisture: Decimal = Decimal("0.550000000000")
    w_bias: Decimal = Decimal("10.000000000000")

    def as_tuple(self) -> tuple[Decimal, Decimal, Decimal, Decimal, Decimal]:
        return (
            self.w_rpm,
            self.w_pressure,
            self.w_airsweep,
            self.w_moisture,
            self.w_bias,
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "w_rpm": str(self.w_rpm),
            "w_pressure": str(self.w_pressure),
            "w_airsweep": str(self.w_airsweep),
            "w_moisture": str(self.w_moisture),
            "w_bias": str(self.w_bias),
        }

    @classmethod
    def from_dict(cls, data: dict[str, str]) -> ModelWeightVector:
        return cls(
            w_rpm=Decimal(data["w_rpm"]),
            w_pressure=Decimal(data["w_pressure"]),
            w_airsweep=Decimal(data["w_airsweep"]),
            w_moisture=Decimal(data["w_moisture"]),
            w_bias=Decimal(data["w_bias"]),
        )


@dataclass(frozen=True)
class MicroBatchGradient:
    """Exact compensated gradient sum staged for a single micro-batch."""

    batch_key: str
    version_id: int
    sample_count: int
    grad_sum: ModelWeightVector
    loss_sum: Decimal
    canonical_digest: str


@dataclass(frozen=True)
class StagedBufferSnapshot:
    """Observable snapshot of unapplied micro-batch gradients."""

    active_version: int
    staged_batches: int
    staged_samples: int
    staged_grad_sum: ModelWeightVector
    discarded_stage_count: int


@dataclass(frozen=True)
class GradientStepResult:
    """Result of committing staged gradients with inverse-sqrt decay and L2 clip."""

    version_id: int
    step_count: int
    sample_count: int
    learning_rate: Decimal
    raw_grad_norm: Decimal
    clipped_grad_norm: Decimal
    was_clipped: bool
    mean_squared_error: Decimal
    weights_before: ModelWeightVector
    weights_after: ModelWeightVector
    step_digest: str
