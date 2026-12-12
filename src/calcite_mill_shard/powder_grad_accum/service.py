"""Inverse-sqrt-decay D97 micro-batch gradient accumulator and version fence."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
import hashlib
import json

from calcite_mill_shard.classifier_intake.contracts import MillTelemetryFrame
from calcite_mill_shard.powder_grad_accum.contracts import (
    GradientStepResult,
    MicroBatchGradient,
    ModelWeightVector,
    StagedBufferSnapshot,
    VersionFenceError,
)

DECIMAL_PREC = 34
LOSS_PREC = 50
QUANT = Decimal("0.000000000001")
ZERO, TWO = Decimal("0"), Decimal("2")
RPM_REF, RPM_SCALE = Decimal("360"), Decimal("100")
PRESSURE_REF, MOISTURE_REF = Decimal("2.0"), Decimal("1.0")
AIRSWEEP_REF, AIRSWEEP_SCALE = Decimal("25000"), Decimal("5000")


def _quant(value: Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = max(DECIMAL_PREC, abs(value.adjusted()) + 18) if value.is_finite() else DECIMAL_PREC
        q = value.quantize(QUANT, rounding=ROUND_HALF_EVEN)
        return ZERO if q == ZERO else q


def _compensated_sum(values: Sequence[Decimal], prec: int = DECIMAL_PREC) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = prec
        total = comp = ZERO
        for val in values:
            nxt = total + val
            comp += ((total - nxt) + val) if abs(total) >= abs(val) else ((val - nxt) + total)
            total = nxt
        return total + comp


class PowderGradAccumService:
    """Accumulates D97 model gradients across micro-batches with rollback fencing."""

    def __init__(
        self,
        initial_weights: ModelWeightVector | None = None,
        base_lr: Decimal = Decimal("0.05"),
        clip_norm: Decimal = Decimal("1.50"),
        initial_version: int = 0,
    ) -> None:
        if base_lr <= ZERO or clip_norm <= ZERO:
            raise ValueError("base_lr and clip_norm must be positive")
        self._weights = initial_weights or ModelWeightVector()
        self._base_lr = base_lr
        self._clip_norm = clip_norm
        self._active_version = initial_version
        self._step_count = 0
        self._staged: list[MicroBatchGradient] = []
        self._discarded_stage_count = 0

    @property
    def active_version(self) -> int:
        return self._active_version

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def weights(self) -> ModelWeightVector:
        return self._weights

    def predict_d97(self, frame: MillTelemetryFrame) -> Decimal:
        """Predict D97 particle diameter (um) from physical mill telemetry."""
        x0, x1, x2, x3 = self._feature_basis(frame)
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            w = self._weights
            return _quant(w.w_rpm * x0 + w.w_pressure * x1 + w.w_airsweep * x2 + w.w_moisture * x3 + w.w_bias)

    def stage_micro_batch(
        self, frames: Iterable[MillTelemetryFrame], batch_key: str, version_id: int
    ) -> MicroBatchGradient:
        """Compute exact per-sample gradients for a micro-batch and stage them."""
        if version_id != self._active_version:
            raise VersionFenceError(f"stale stage version={version_id}, active={self._active_version}")
        ordered = sorted(frames, key=lambda f: f.canonical_key)
        g_lists: list[list[Decimal]] = [[], [], [], [], []]
        losses: list[Decimal] = []

        with localcontext() as ctx:
            ctx.prec = LOSS_PREC
            w = self._weights
            for frame in ordered:
                x0, x1, x2, x3 = self._feature_basis(frame)
                pred = w.w_rpm * x0 + w.w_pressure * x1 + w.w_airsweep * x2 + w.w_moisture * x3 + w.w_bias
                err = pred - frame.d97_um
                two_err = TWO * err
                for idx, feat in enumerate((x0, x1, x2, x3, Decimal("1"))):
                    g_lists[idx].append(two_err * feat)
                losses.append(err * err)

            grad_sum = ModelWeightVector(*(_compensated_sum(col, prec=LOSS_PREC) for col in g_lists))
            loss_sum = _compensated_sum(losses, prec=LOSS_PREC)

        staged = MicroBatchGradient(
            batch_key=batch_key,
            version_id=version_id,
            sample_count=len(ordered),
            grad_sum=grad_sum,
            loss_sum=loss_sum,
            canonical_digest=self._hash_grad(version_id, len(ordered), grad_sum, loss_sum),
        )
        self._staged.append(staged)
        return staged

    def commit_step(self, expected_version: int, next_version: int) -> GradientStepResult:
        """Apply accumulated micro-batch gradients using inverse-sqrt decay and L2 clip."""
        if expected_version != self._active_version:
            raise VersionFenceError(f"stale commit version={expected_version}, active={self._active_version}")
        total_samples = sum(item.sample_count for item in self._staged)
        weights_before = self._weights

        if total_samples == 0:
            self._staged.clear()
            self._active_version = next_version
            return GradientStepResult(
                next_version, self._step_count, 0, _quant(self._compute_lr(self._step_count)),
                ZERO, ZERO, False, ZERO, weights_before, weights_before,
                self._hash_step(next_version, self._step_count, weights_before, ZERO, ZERO),
            )

        with localcontext() as ctx:
            ctx.prec = LOSS_PREC
            n_dec = Decimal(total_samples)
            raw_g = [
                _compensated_sum([s.grad_sum.as_tuple()[i] for s in self._staged], prec=LOSS_PREC) / n_dec
                for i in range(5)
            ]
            mse = _compensated_sum([s.loss_sum for s in self._staged], prec=LOSS_PREC) / n_dec
            sq_norm = _compensated_sum([c * c for c in raw_g], prec=LOSS_PREC)
            raw_norm = sq_norm.sqrt() if sq_norm > ZERO else ZERO
            was_clipped = raw_norm > self._clip_norm
            if was_clipped and raw_norm > ZERO:
                scale = self._clip_norm / raw_norm
                clipped, clipped_norm = [c * scale for c in raw_g], self._clip_norm
            else:
                clipped, clipped_norm = raw_g, raw_norm

            lr = self._compute_lr(self._step_count)
            old_t = weights_before.as_tuple()
            weights_after = ModelWeightVector(*(_quant(old_t[i] - lr * clipped[i]) for i in range(5)))

        self._weights = weights_after
        self._step_count += 1
        self._active_version = next_version
        self._staged.clear()
        return GradientStepResult(
            next_version, self._step_count, total_samples, _quant(lr), _quant(raw_norm),
            _quant(clipped_norm), was_clipped, _quant(mse), weights_before, weights_after,
            self._hash_step(next_version, self._step_count, weights_after, raw_norm, mse),
        )

    def rollback_to_version(
        self, target_version: int, restored_weights: ModelWeightVector, restored_step: int
    ) -> StagedBufferSnapshot:
        """Atomically discard staged micro-batch buffers and restore checkpoint weights."""
        self._discarded_stage_count += len(self._staged)
        self._staged.clear()
        self._active_version = target_version
        self._weights = restored_weights
        self._step_count = restored_step
        return self.buffer_snapshot()

    def buffer_snapshot(self) -> StagedBufferSnapshot:
        """Inspect currently staged micro-batches without mutating state."""
        total_samples = sum(s.sample_count for s in self._staged)
        grad_sum = ModelWeightVector(
            *(_quant(_compensated_sum([s.grad_sum.as_tuple()[i] for s in self._staged])) for i in range(5))
        )
        return StagedBufferSnapshot(
            self._active_version, len(self._staged), total_samples, grad_sum, self._discarded_stage_count
        )

    def _compute_lr(self, step_count: int) -> Decimal:
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            return self._base_lr / Decimal(1 + step_count).sqrt()

    @staticmethod
    def _feature_basis(frame: MillTelemetryFrame) -> tuple[Decimal, Decimal, Decimal, Decimal]:
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            return (
                (frame.rotor_rpm - RPM_REF) / RPM_SCALE,
                frame.grinding_pressure_mpa - PRESSURE_REF,
                (frame.air_sweep_m3h - AIRSWEEP_REF) / AIRSWEEP_SCALE,
                frame.feed_moisture_pct - MOISTURE_REF,
            )

    @staticmethod
    def _hash_grad(version_id: int, sample_count: int, grad_sum: ModelWeightVector, loss_sum: Decimal) -> str:
        payload = {
            "v": version_id, "n": sample_count, "loss": str(_quant(loss_sum)),
            "g": {k: str(_quant(Decimal(v))) for k, v in grad_sum.to_dict().items()},
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    @staticmethod
    def _hash_step(version_id: int, step_count: int, weights: ModelWeightVector, raw_norm: Decimal, mse: Decimal) -> str:
        payload = {
            "v": version_id, "step": step_count, "w": weights.to_dict(),
            "norm": str(_quant(raw_norm)), "mse": str(_quant(mse)),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
