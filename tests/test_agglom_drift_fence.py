"""Unit tests for agglom_drift_fence shifted softmax, quarantine, and fencing."""

from __future__ import annotations

from decimal import Decimal
import unittest

from calcite_mill_shard.agglom_drift_fence import (
    AgglomDriftFenceService,
    DriftVersionFenceError,
)
from calcite_mill_shard.classifier_intake import MillTelemetryFrame
from calcite_mill_shard.grinder_shard_fold import GrinderShardFoldService


def _channel_frames(wheel_ch: str, d97_vals: list[str], start_seq: int = 1) -> list[MillTelemetryFrame]:
    return [
        MillTelemetryFrame(
            mill_line="VRM-A",
            wheel_ch=wheel_ch,
            laser_seq=start_seq + i,
            event_ts_ms=10_000 + i * 100,
            rotor_rpm=Decimal("340"),
            grinding_pressure_mpa=Decimal("2.0"),
            air_sweep_m3h=Decimal("24000"),
            feed_moisture_pct=Decimal("0.9"),
            d50_um=Decimal("2.5"),
            d97_um=Decimal(v),
        )
        for i, v in enumerate(d97_vals)
    ]


class TestAgglomDriftFence(unittest.TestCase):
    """Tests for shifted softmax stability, outlier quarantine, and version fencing."""

    def setUp(self) -> None:
        self.fold = GrinderShardFoldService()
        self.svc = AgglomDriftFenceService(default_baseline_d97_um=Decimal("10.0"))

    def test_shifted_softmax_handles_extreme_positive_scores_without_overflow(self) -> None:
        weights = self.svc.shifted_softmax(
            {"W1": Decimal("5000"), "W2": Decimal("4999"), "W3": Decimal("4998")}
        )
        self.assertEqual(len(weights), 3)
        self.assertTrue(all(v.is_finite() and v > Decimal("0") for v in weights.values()))
        self.assertLessEqual(abs(sum(weights.values()) - Decimal("1")), Decimal("0.000001"))
        self.assertGreater(weights["W1"], weights["W2"])

    def test_shifted_softmax_handles_extreme_negative_scores_without_underflow_nan(self) -> None:
        weights = self.svc.shifted_softmax(
            {"W1": Decimal("-5000"), "W2": Decimal("-5001"), "W3": Decimal("-9999")}
        )
        self.assertTrue(all(v.is_finite() and v >= Decimal("0") for v in weights.values()))
        self.assertLessEqual(abs(sum(weights.values()) - Decimal("1")), Decimal("0.000001"))
        self.assertGreater(weights["W1"], weights["W2"])
        self.assertEqual(weights["W3"], Decimal("0"))

    def test_anomalous_outlier_wheel_is_quarantined_from_weighted_d97(self) -> None:
        frames = (
            _channel_frames("W1", ["9.9", "10.1", "10.0"], 1)
            + _channel_frames("W2", ["10.2", "9.8", "10.0"], 10)
            + _channel_frames("W3", ["10.1", "9.9", "10.0"], 20)
            + _channel_frames("W4", ["42.0", "45.0", "43.5"], 30)
        )
        folded = self.fold.merge_shards([self.fold.fold_frames(frames)])
        report = self.svc.evaluate_fold(folded, version_id=1)

        self.assertIn("W4", report.quarantined_channels)
        self.assertNotIn("W4", report.healthy_channels)
        self.assertEqual(report.channel_statuses["W4"].softmax_weight, Decimal("0"))
        self.assertTrue(report.alert_triggered)
        self.assertLess(report.weighted_d97_um, Decimal("11.0"))

    def test_healthy_channels_produce_normalized_weights_without_alert(self) -> None:
        frames = (
            _channel_frames("W1", ["9.9", "10.0"], 1)
            + _channel_frames("W2", ["10.1", "10.0"], 10)
            + _channel_frames("W3", ["10.0", "10.1"], 20)
        )
        folded = self.fold.merge_shards([self.fold.fold_frames(frames)])
        report = self.svc.evaluate_fold(folded, version_id=1)
        self.assertEqual(report.quarantined_channels, ())
        self.assertFalse(report.alert_triggered)
        total_w = sum(s.softmax_weight for s in report.channel_statuses.values())
        self.assertLessEqual(abs(total_w - Decimal("1")), Decimal("0.000001"))

    def test_classifier_version_fence_rejects_stale_evaluation(self) -> None:
        frames = _channel_frames("W1", ["10.0", "10.1"], 1)
        folded = self.fold.merge_shards([self.fold.fold_frames(frames)])
        self.svc.evaluate_fold(folded, version_id=3)
        with self.assertRaises(DriftVersionFenceError):
            self.svc.evaluate_fold(folded, version_id=2)

    def test_reset_to_version_restores_baseline_and_fences_future_state(self) -> None:
        f1 = self.fold.merge_shards([self.fold.fold_frames(_channel_frames("W1", ["10.2"], 1))])
        f2 = self.fold.merge_shards([self.fold.fold_frames(_channel_frames("W1", ["16.0"], 2))])
        self.svc.evaluate_fold(f1, version_id=1)
        b1 = self.svc.current_baseline_d97
        self.svc.evaluate_fold(f2, version_id=2)
        self.assertNotEqual(self.svc.current_baseline_d97, b1)

        self.svc.reset_to_version(1)
        self.assertEqual(self.svc.active_version, 1)
        self.assertEqual(self.svc.current_baseline_d97, b1)

    def test_empty_fold_handled_cleanly(self) -> None:
        empty = self.fold.merge_shards([self.fold.fold_frames([])])
        report = self.svc.evaluate_fold(empty, version_id=1)
        self.assertEqual(report.healthy_channels, ())
        self.assertEqual(report.weighted_d97_um, Decimal("0"))
        self.assertFalse(report.alert_triggered)


if __name__ == "__main__":
    unittest.main()
