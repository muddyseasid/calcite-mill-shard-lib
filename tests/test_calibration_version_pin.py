"""Unit tests for calibration-version pinning during classifier intake."""

from __future__ import annotations

import unittest

from calcite_mill_shard.classifier_intake import (
    ClassifierIntakeService,
    FrameRejectionReason,
    IntakeWindowPolicy,
    MillTelemetryFrame,
)


def _row(seq: int, version: str, **overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "mill_line": "VRM-A",
        "wheel_ch": f"W{(seq % 4) + 1}",
        "laser_seq": seq,
        "event_ts_ms": 10_000 + seq,
        "rotor_rpm": "340.5",
        "grinding_pressure_mpa": "2.1",
        "air_sweep_m3h": "24500.0",
        "feed_moisture_pct": "0.85",
        "d50_um": "2.40",
        "d97_um": "9.80",
        "calibration_version": version,
    }
    row.update(overrides)
    return row


class TestCalibrationVersionPin(unittest.TestCase):
    """A single batch may only carry particle size data from one calibration version."""

    def setUp(self) -> None:
        self.svc = ClassifierIntakeService(default_shard_count=4)
        self.policy = IntakeWindowPolicy(
            cutoff_ts_ms=50_000,
            shard_count=4,
            expected_calibration_version="calib-v2",
        )

    def test_unversioned_frames_default_to_legacy_version(self) -> None:
        row = _row(1, "legacy-v1")
        del row["calibration_version"]
        policy = IntakeWindowPolicy(cutoff_ts_ms=50_000, shard_count=4)
        res = self.svc.ingest_frames([row], policy)
        self.assertEqual(res.calibration_version, "legacy-v1")
        self.assertEqual(res.accepted[0].calibration_version, "legacy-v1")
        self.assertTrue(res.version_pin_held)

    def test_pinned_batch_accepts_only_expected_version(self) -> None:
        rows = [_row(1, "calib-v2"), _row(2, "calib-v2")]
        res = self.svc.ingest_frames(rows, self.policy)
        self.assertEqual(len(res.accepted), 2)
        self.assertEqual(res.calibration_version, "calib-v2")
        self.assertEqual(res.version_mix_count, 0)
        self.assertTrue(res.version_pin_held)

    def test_mixed_version_batch_is_split_and_foreign_version_quarantined(self) -> None:
        rows = [
            _row(1, "calib-v2"),
            _row(2, "legacy-v1"),
            _row(3, "calib-v2"),
            _row(4, "legacy-v1"),
        ]
        res = self.svc.ingest_frames(rows, self.policy)
        self.assertEqual(len(res.accepted), 2)
        self.assertTrue(
            all(f.calibration_version == "calib-v2" for f in res.accepted)
        )
        self.assertEqual(res.version_mix_count, 2)
        self.assertFalse(res.version_pin_held)
        reasons = {r.reason for r in res.rejected}
        self.assertIn(FrameRejectionReason.CALIBRATION_VERSION_MIX, reasons)
        # Shards must never contain a foreign-version frame.
        for shard in res.shards:
            self.assertTrue(
                all(f.calibration_version == "calib-v2" for f in shard.frames)
            )

    def test_unpinned_policy_deterministically_keeps_sorted_lowest_version(self) -> None:
        policy = IntakeWindowPolicy(cutoff_ts_ms=50_000, shard_count=4)
        rows = [_row(1, "calib-v2"), _row(2, "legacy-v1")]
        res_a = self.svc.ingest_frames(rows, policy)
        res_b = self.svc.ingest_frames(list(reversed(rows)), policy)
        self.assertEqual(res_a.calibration_version, res_b.calibration_version)
        self.assertEqual(res_a.calibration_version, "calib-v2")
        self.assertEqual(
            [f.canonical_key for f in res_a.accepted],
            [f.canonical_key for f in res_b.accepted],
        )

    def test_malformed_calibration_version_is_rejected(self) -> None:
        rows = [_row(1, "calib-v2"), _row(2, "calib-v2", calibration_version="")]
        res = self.svc.ingest_frames(rows, self.policy)
        self.assertEqual(len(res.accepted), 1)
        reasons = {r.reason for r in res.rejected}
        self.assertIn(FrameRejectionReason.MALFORMED_CALIBRATION_VERSION, reasons)
        self.assertEqual(res.version_mix_count, 1)

    def test_frame_objects_carry_version_through_ingest(self) -> None:
        frame = MillTelemetryFrame(
            mill_line="VRM-A", wheel_ch="W1", laser_seq=9, event_ts_ms=11_000,
            rotor_rpm=340, grinding_pressure_mpa=2, air_sweep_m3h=24000,
            feed_moisture_pct=1, d50_um=2.4, d97_um=9.8,
            calibration_version="calib-v2",
        )
        res = self.svc.ingest_frames([frame], self.policy)
        self.assertEqual(res.accepted[0].calibration_version, "calib-v2")

    def test_shuffled_arrival_with_mix_keeps_deterministic_pinned_output(self) -> None:
        rows = [_row(i, "calib-v2" if i % 2 else "legacy-v1") for i in range(1, 13)]
        res = self.svc.ingest_frames(rows, self.policy)
        expected_keys = sorted(
            f.canonical_key for f in res.accepted
        )
        self.assertEqual([f.canonical_key for f in res.accepted], expected_keys)
        self.assertTrue(
            all(f.calibration_version == "calib-v2" for f in res.accepted)
        )


if __name__ == "__main__":
    unittest.main()
