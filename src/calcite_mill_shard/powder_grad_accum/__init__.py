"""Inverse-sqrt-decay micro-batch gradient accumulator with version fencing."""

from calcite_mill_shard.powder_grad_accum.contracts import (
    GradientStepResult,
    MicroBatchGradient,
    ModelWeightVector,
    StagedBufferSnapshot,
    VersionFenceError,
)
from calcite_mill_shard.powder_grad_accum.service import PowderGradAccumService

__all__ = [
    "GradientStepResult",
    "MicroBatchGradient",
    "ModelWeightVector",
    "PowderGradAccumService",
    "StagedBufferSnapshot",
    "VersionFenceError",
]
