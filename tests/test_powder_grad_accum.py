"""Unit tests for powder_grad_accum inverse-sqrt decay and rollback fencing."""

from __future__ import annotations

from decimal import Decimal
import random
import unittest

from calcite_mill_shard.classifier_intake import MillTelemetryFrame
from calcite_mill_shard.powder_grad_accum import (
    ModelWeightVector,
    PowderGradAccumService,
    VersionFenceError,
)


def _sample_frames(count: int = 8, d97_bias: Decimal = Decimal("0")) -> list[MillTelemetryFrame]:
    rng = random.Random(1509)
    out: list[MillTelemetryFrame] = []
    for idx in range(count):
        out.append(
            MillTelemetryFrame(
                mill_line="VRM-A",
                wheel_ch=f"W{(idx % 4) + 1}",
                laser_seq=idx + 1,
                event_ts_ms=10_000 + idx * 100,
                rotor_rpm=Decimal(str(round(320 + rng.uniform(-30, 50), 3))),
                grinding_pressure_mpa=Decimal(str(round(1.9 + rng.uniform(-0.3, 0.4), 3))),
                air_sweep_m3h=Decimal(str(round(24000 + rng.uniform(-2000, 2000), 2))),
                feed_moisture_pct=Decimal(str(round(1.0 + rng.uniform(-0.3, 0.4), 3))),
                d50_um=Decimal("2.5"),
                d97_um=Decimal(str(round(10.5 + rng.uniform(-1.0, 1.5), 4))) + d97_bias,
            )
        )
    return out


class TestPowderGradAccum(unittest.TestCase):
    """Tests for micro-batch gradient parity, L2 clipping, inverse-sqrt decay, and rollback."""

    def test_micro_batch_accumulation_matches_full_batch_exactly(self) -> None:
        frames = _sample_frames(12)
        svc_full = PowderGradAccumService(initial_version=0)
        svc_full.stage_micro_batch(frames, "full", version_id=0)
        res_full = svc_full.commit_step(expected_version=0, next_version=1)

        svc_micro = PowderGradAccumService(initial_version=0)
        for i in range(0, len(frames), 3):
            svc_micro.stage_micro_batch(frames[i : i + 3], f"mb-{i}", version_id=0)
        res_micro = svc_micro.commit_step(expected_version=0, next_version=1)

        self.assertEqual(res_full.step_digest, res_micro.step_digest)
        self.assertEqual(res_full.weights_after, res_micro.weights_after)

    def test_inverse_sqrt_learning_rate_decays_monotonically(self) -> None:
        frames = _sample_frames(4)
        svc = PowderGradAccumService(base_lr=Decimal("0.10"), initial_version=0)
        lrs: list[Decimal] = []
        for ver in range(4):
            svc.stage_micro_batch(frames, f"b-{ver}", version_id=ver)
            step = svc.commit_step(expected_version=ver, next_version=ver + 1)
            lrs.append(step.learning_rate)
        self.assertEqual(lrs[0], Decimal("0.10"))
        self.assertGreater(lrs[0], lrs[1])
        self.assertGreater(lrs[1], lrs[2])
        self.assertGreater(lrs[2], lrs[3])

    def test_l2_norm_clipping_caps_large_gradients(self) -> None:
        frames = _sample_frames(6, d97_bias=Decimal("40.0"))
        svc = PowderGradAccumService(clip_norm=Decimal("1.00"), initial_version=0)
        svc.stage_micro_batch(frames, "spike", version_id=0)
        step = svc.commit_step(expected_version=0, next_version=1)
        self.assertTrue(step.was_clipped)
        self.assertGreater(step.raw_grad_norm, Decimal("1.00"))
        self.assertEqual(step.clipped_grad_norm, Decimal("1.00"))

    def test_version_fence_blocks_stale_stage_and_commit(self) -> None:
        frames = _sample_frames(4)
        svc = PowderGradAccumService(initial_version=2)
        with self.assertRaises(VersionFenceError):
            svc.stage_micro_batch(frames, "stale-stage", version_id=1)
        with self.assertRaises(VersionFenceError):
            svc.commit_step(expected_version=1, next_version=3)

    def test_rollback_discards_staged_micro_batches_and_restores_weights(self) -> None:
        frames = _sample_frames(4)
        initial_w = ModelWeightVector()
        svc = PowderGradAccumService(initial_weights=initial_w, initial_version=0)
        svc.stage_micro_batch(frames, "b1", version_id=0)
        step1 = svc.commit_step(expected_version=0, next_version=1)

        # Stage pending micro-batch at v1 that must not survive rollback to v0
        svc.stage_micro_batch(frames, "pending-v1", version_id=1)
        self.assertEqual(svc.buffer_snapshot().staged_batches, 1)

        snap = svc.rollback_to_version(
            target_version=0, restored_weights=initial_w, restored_step=0
        )
        self.assertEqual(snap.active_version, 0)
        self.assertEqual(snap.staged_batches, 0)
        self.assertEqual(snap.discarded_stage_count, 1)
        self.assertEqual(svc.weights, initial_w)
        self.assertNotEqual(step1.weights_after, initial_w)

    def test_empty_commit_advances_version_without_mutating_weights(self) -> None:
        svc = PowderGradAccumService(initial_version=0)
        before = svc.weights
        step = svc.commit_step(expected_version=0, next_version=1)
        self.assertEqual(step.sample_count, 0)
        self.assertEqual(step.weights_after, before)
        self.assertEqual(svc.active_version, 1)

    def test_predict_d97_returns_finite_decimal(self) -> None:
        frame = _sample_frames(1)[0]
        svc = PowderGradAccumService()
        pred = svc.predict_d97(frame)
        self.assertTrue(pred.is_finite())
        self.assertGreater(pred, Decimal("0"))


if __name__ == "__main__":
    unittest.main()
