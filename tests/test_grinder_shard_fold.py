"""Unit tests for grinder_shard_fold two-level compensated Decimal fold."""

from __future__ import annotations

from decimal import Decimal
import random
import unittest

from calcite_mill_shard.classifier_intake import (
    ClassifierIntakeService,
    IntakeWindowPolicy,
    MillTelemetryFrame,
)
from calcite_mill_shard.grinder_shard_fold import GrinderShardFoldService


def _build_frames(count: int = 16, offset: Decimal = Decimal("0")) -> list[MillTelemetryFrame]:
    rng = random.Random(1509)
    channels = ("W1", "W2", "W3", "W4")
    frames: list[MillTelemetryFrame] = []
    for idx in range(count):
        d50 = Decimal(str(round(2.3 + rng.uniform(-0.3, 0.4), 4))) + offset
        d97 = d50 + Decimal(str(round(7.5 + rng.uniform(-0.8, 1.1), 4)))
        frames.append(
            MillTelemetryFrame(
                mill_line="VRM-A" if idx % 2 == 0 else "VRM-B",
                wheel_ch=channels[idx % 4],
                laser_seq=idx + 1,
                event_ts_ms=10_000 + idx * 250,
                rotor_rpm=Decimal(str(round(330 + rng.uniform(-20, 40), 3))),
                grinding_pressure_mpa=Decimal(str(round(2.0 + rng.uniform(-0.2, 0.3), 3))),
                air_sweep_m3h=Decimal(str(round(24000 + rng.uniform(-1500, 1800), 2))),
                feed_moisture_pct=Decimal(str(round(0.9 + rng.uniform(-0.2, 0.3), 3))),
                d50_um=d50,
                d97_um=d97,
            )
        )
    return frames


class TestGrinderShardFold(unittest.TestCase):
    """Tests for batch-size, permutation, shard-count, offset invariance, and retraction."""

    def setUp(self) -> None:
        self.fold = GrinderShardFoldService()
        self.intake = ClassifierIntakeService(default_shard_count=4)

    def test_single_micro_and_full_batch_produce_identical_digest(self) -> None:
        frames = _build_frames(16)
        full_res = self.fold.merge_shards([self.fold.fold_frames(frames, shard_id=0)])
        single_res = self.fold.merge_shards(
            [self.fold.fold_frames([f], shard_id=i) for i, f in enumerate(frames)]
        )
        micro_res = self.fold.merge_shards(
            [
                self.fold.fold_frames(frames[i : i + 4], shard_id=i // 4)
                for i in range(0, len(frames), 4)
            ]
        )
        self.assertEqual(full_res.fold_digest, single_res.fold_digest)
        self.assertEqual(full_res.fold_digest, micro_res.fold_digest)
        self.assertEqual(full_res.d97_variance, single_res.d97_variance)

    def test_shuffled_and_hash_sharded_equivalence(self) -> None:
        frames = _build_frames(20)
        shuffled = list(frames)
        random.Random(42).shuffle(shuffled)
        policy = IntakeWindowPolicy(cutoff_ts_ms=999_999, shard_count=5)
        intake_res = self.intake.ingest_frames(shuffled, policy)

        full_res = self.fold.merge_shards([self.fold.fold_frames(frames)])
        sharded_res = self.fold.merge_shards(
            [self.fold.fold_shard(sh) for sh in intake_res.shards]
        )
        self.assertEqual(full_res.fold_digest, sharded_res.fold_digest)
        self.assertEqual(full_res.d97_mean, sharded_res.d97_mean)

    def test_large_offset_variance_preserved_across_two_level_merge(self) -> None:
        offset = Decimal("1000000000000")
        base = _build_frames(12)
        shifted = _build_frames(12, offset=offset)

        base_res = self.fold.merge_shards(
            [self.fold.fold_frames(base[i : i + 3], shard_id=i) for i in range(0, 12, 3)]
        )
        shift_res = self.fold.merge_shards(
            [self.fold.fold_frames(shifted[i : i + 3], shard_id=i) for i in range(0, 12, 3)]
        )
        self.assertEqual(base_res.d97_variance, shift_res.d97_variance)
        self.assertEqual(base_res.span_mean, shift_res.span_mean)
        self.assertEqual(base_res.d97_mean + offset, shift_res.d97_mean)

    def test_late_channel_retraction_matches_clean_exclusion(self) -> None:
        frames = _build_frames(16)
        policy = IntakeWindowPolicy(cutoff_ts_ms=999_999, shard_count=4)
        intake_res = self.intake.ingest_frames(frames, policy)
        full_fold = self.fold.merge_shards(
            [self.fold.fold_shard(sh) for sh in intake_res.shards]
        )
        retracted = self.fold.retract_channel(full_fold, "W2")
        clean_frames = [f for f in frames if f.wheel_ch != "W2"]
        clean_fold = self.fold.merge_shards([self.fold.fold_frames(clean_frames)])

        self.assertEqual(retracted.fold_digest, clean_fold.fold_digest)
        self.assertNotIn("W2", retracted.channel_summaries)
        self.assertEqual(retracted.retracted_channels, ("W2",))

    def test_empty_shard_merge_returns_zeroed_result(self) -> None:
        empty_shard = self.fold.fold_frames([], shard_id=0)
        merged = self.fold.merge_shards([empty_shard])
        self.assertEqual(merged.active_count, 0)
        self.assertEqual(merged.d97_mean, Decimal("0"))
        self.assertEqual(merged.d97_variance, Decimal("0"))

    def test_retract_all_channels_returns_empty_fold(self) -> None:
        frames = _build_frames(4)
        folded = self.fold.merge_shards([self.fold.fold_frames(frames)])
        for ch in ("W1", "W2", "W3", "W4"):
            folded = self.fold.retract_channel(folded, ch)
        self.assertEqual(folded.active_count, 0)
        self.assertEqual(folded.d97_mean, Decimal("0"))

    def test_constant_metric_shard_has_exact_zero_variance(self) -> None:
        frames = [
            MillTelemetryFrame(
                mill_line="VRM-A",
                wheel_ch="W1",
                laser_seq=i,
                event_ts_ms=10_000 + i,
                rotor_rpm=Decimal("350"),
                grinding_pressure_mpa=Decimal("2.0"),
                air_sweep_m3h=Decimal("24000"),
                feed_moisture_pct=Decimal("1.0"),
                d50_um=Decimal("2.5"),
                d97_um=Decimal("10.0"),
            )
            for i in range(1, 7)
        ]
        res = self.fold.merge_shards(
            [self.fold.fold_frames(frames[:3], 0), self.fold.fold_frames(frames[3:], 1)]
        )
        self.assertEqual(res.d97_mean, Decimal("10.0"))
        self.assertEqual(res.d97_variance, Decimal("0"))


if __name__ == "__main__":
    unittest.main()
