"""Unit tests for micron_span_norm midrange-anchored scaling and edge guards."""

from __future__ import annotations

from decimal import Decimal
import unittest

from calcite_mill_shard.classifier_intake import MillTelemetryFrame
from calcite_mill_shard.micron_span_norm import MicronSpanNormService


def _mk_frame(
    seq: int,
    wheel_ch: str = "W1",
    d50: str = "2.5",
    d97: str = "10.0",
    rpm: str = "340.0",
) -> MillTelemetryFrame:
    return MillTelemetryFrame(
        mill_line="VRM-A",
        wheel_ch=wheel_ch,
        laser_seq=seq,
        event_ts_ms=10_000 + seq * 100,
        rotor_rpm=Decimal(rpm),
        grinding_pressure_mpa=Decimal("2.0"),
        air_sweep_m3h=Decimal("24000"),
        feed_moisture_pct=Decimal("0.9"),
        d50_um=Decimal(d50),
        d97_um=Decimal(d97),
    )


class TestMicronSpanNorm(unittest.TestCase):
    """Tests for large-offset invariance, zero-variance, empty channels, and rollback."""

    def test_large_offset_shift_invariance_1e12(self) -> None:
        offset = Decimal("1000000000000")
        base_frames = [
            _mk_frame(1, "W1", "2.10", "9.20"),
            _mk_frame(2, "W1", "2.45", "10.15"),
            _mk_frame(3, "W2", "2.80", "11.30"),
            _mk_frame(4, "W2", "2.35", "9.85"),
        ]
        shifted_frames = [
            _mk_frame(
                f.laser_seq,
                f.wheel_ch,
                str(f.d50_um + offset),
                str(f.d97_um + offset),
            )
            for f in base_frames
        ]
        res_base = MicronSpanNormService().normalize_batch(base_frames, version_id=1)
        res_shift = MicronSpanNormService().normalize_batch(shifted_frames, version_id=1)

        self.assertEqual(
            res_base.global_stats["d97_um"].variance,
            res_shift.global_stats["d97_um"].variance,
        )
        self.assertEqual(
            res_base.global_stats["d97_um"].std_dev,
            res_shift.global_stats["d97_um"].std_dev,
        )
        self.assertEqual(
            res_base.global_stats["span_um"].mean,
            res_shift.global_stats["span_um"].mean,
        )
        for va, vb in zip(
            res_base.normalized_frames, res_shift.normalized_frames, strict=True
        ):
            self.assertEqual(va.z_scores["d97_um"], vb.z_scores["d97_um"])
            self.assertEqual(va.z_scores["span_um"], vb.z_scores["span_um"])

    def test_zero_variance_channel_guarded_without_nan(self) -> None:
        frames = [_mk_frame(i, "W1", "2.50", "10.00", "350.0") for i in range(1, 5)]
        res = MicronSpanNormService().normalize_batch(frames, version_id=1)
        stat = res.global_stats["d97_um"]
        self.assertTrue(stat.constant_channel)
        self.assertEqual(stat.variance, Decimal("0"))
        self.assertEqual(stat.std_dev, Decimal("0"))
        for vec in res.normalized_frames:
            self.assertEqual(vec.z_scores["d97_um"], Decimal("0"))

    def test_empty_channel_returns_safe_zero_profile(self) -> None:
        frames = [_mk_frame(1, "W1", "2.3", "9.5"), _mk_frame(2, "W1", "2.7", "10.5")]
        res = MicronSpanNormService().normalize_batch(
            frames, version_id=1, expected_channels=("W1", "W2")
        )
        w2 = res.channel_profiles["W2"]
        self.assertTrue(w2.empty_channel)
        self.assertEqual(w2.sample_count, 0)
        self.assertTrue(w2.feature_stats["d97_um"].empty_channel)
        self.assertEqual(w2.feature_stats["d97_um"].mean, Decimal("0"))

    def test_completely_empty_batch_safe(self) -> None:
        res = MicronSpanNormService().normalize_batch([], version_id=1)
        self.assertEqual(len(res.normalized_frames), 0)
        self.assertTrue(res.global_stats["d97_um"].empty_channel)

    def test_permutation_invariance_of_norm_digest(self) -> None:
        frames = [
            _mk_frame(1, "W1", "2.1", "9.1", "330"),
            _mk_frame(2, "W2", "2.6", "10.8", "355"),
            _mk_frame(3, "W1", "2.9", "11.4", "370"),
            _mk_frame(4, "W2", "2.2", "9.6", "340"),
        ]
        out_a = MicronSpanNormService().normalize_batch(frames, version_id=1)
        out_b = MicronSpanNormService().normalize_batch(list(reversed(frames)), version_id=1)
        self.assertEqual(out_a.norm_digest, out_b.norm_digest)

    def test_reset_for_version_discards_newer_profiles(self) -> None:
        svc = MicronSpanNormService(initial_version=0)
        svc.normalize_batch([_mk_frame(1, "W1", "2.2", "9.4")], version_id=1)
        svc.normalize_batch([_mk_frame(2, "W9", "2.9", "12.8")], version_id=2)
        self.assertIn("W9", svc.latest_profiles)
        svc.reset_for_version(1)
        self.assertEqual(svc.active_version, 1)
        self.assertNotIn("W9", svc.latest_profiles)
        self.assertIn("W1", svc.latest_profiles)

    def test_snapshot_anchors_returns_midrange_strings(self) -> None:
        svc = MicronSpanNormService(initial_version=0)
        svc.normalize_batch(
            [_mk_frame(1, "W1", "2.0", "8.0"), _mk_frame(2, "W1", "3.0", "12.0")],
            version_id=1,
        )
        anchors = svc.snapshot_anchors()
        self.assertEqual(Decimal(anchors["W1"]["d97_um"]), Decimal("10.0"))
        self.assertEqual(Decimal(anchors["W1"]["d50_um"]), Decimal("2.5"))


if __name__ == "__main__":
    unittest.main()
