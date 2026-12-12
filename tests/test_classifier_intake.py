"""Unit tests for classifier_intake telemetry validation and causal sharding."""

from __future__ import annotations

from decimal import Decimal
import unittest

from calcite_mill_shard.classifier_intake import (
    ClassifierIntakeService,
    FrameRejectionReason,
    IntakeWindowPolicy,
)


def _sample_row(
    seq: int = 1,
    wheel_ch: str = "W1",
    ts_ms: int = 10_000,
    **overrides: object,
) -> dict[str, object]:
    row: dict[str, object] = {
        "mill_line": "VRM-A",
        "wheel_ch": wheel_ch,
        "laser_seq": seq,
        "event_ts_ms": ts_ms,
        "rotor_rpm": "340.5",
        "grinding_pressure_mpa": "2.1",
        "air_sweep_m3h": "24500.0",
        "feed_moisture_pct": "0.85",
        "d50_um": "2.40",
        "d97_um": "9.80",
    }
    row.update(overrides)
    return row


class TestClassifierIntake(unittest.TestCase):
    """Tests for causal cutoff, mask isolation, non-finite checks, and sharding."""

    def setUp(self) -> None:
        self.svc = ClassifierIntakeService(default_shard_count=4)
        self.policy = IntakeWindowPolicy(
            cutoff_ts_ms=20_000, window_start_ts_ms=5_000, shard_count=4
        )

    def test_causal_window_cutoff_excludes_future_and_pre_window(self) -> None:
        rows = [
            _sample_row(seq=1, ts_ms=4_999),
            _sample_row(seq=2, ts_ms=10_000),
            _sample_row(seq=3, ts_ms=20_000),
            _sample_row(seq=4, ts_ms=20_001),
        ]
        res = self.svc.ingest_frames(rows, self.policy)
        self.assertEqual(len(res.accepted), 2)
        self.assertEqual([f.laser_seq for f in res.accepted], [2, 3])
        self.assertEqual(res.future_cutoff_count, 1)
        reasons = {r.reason for r in res.rejected}
        self.assertIn(FrameRejectionReason.FUTURE_TIMESTAMP, reasons)
        self.assertIn(FrameRejectionReason.PRE_WINDOW_TIMESTAMP, reasons)

    def test_padded_and_bypass_masks_isolated_even_with_nan_payload(self) -> None:
        rows = [
            _sample_row(seq=1),
            _sample_row(seq=2, is_padded=True, rotor_rpm=float("nan"), d97_um=float("inf")),
            _sample_row(seq=3, is_bypass=True, d50_um=-5.0),
        ]
        res = self.svc.ingest_frames(rows, self.policy)
        self.assertEqual(len(res.accepted), 1)
        self.assertEqual(res.masked_count, 2)
        self.assertEqual(res.non_finite_count, 0)

    def test_non_finite_values_rejected_cleanly(self) -> None:
        rows = [
            _sample_row(seq=1, rotor_rpm=float("nan")),
            _sample_row(seq=2, d97_um=float("inf")),
            _sample_row(seq=3, feed_moisture_pct="not-a-number"),
            _sample_row(seq=4, d50_um=Decimal("NaN")),
        ]
        res = self.svc.ingest_frames(rows, self.policy)
        self.assertEqual(len(res.accepted), 0)
        self.assertEqual(res.non_finite_count, 4)

    def test_physical_bounds_reject_invalid_d97_less_than_d50_or_excess_rpm(self) -> None:
        rows = [
            _sample_row(seq=1, d50_um="10.0", d97_um="8.0"),
            _sample_row(seq=2, rotor_rpm="2500.0"),
            _sample_row(seq=3, d50_um="0.0", d97_um="5.0"),
            _sample_row(seq=4),
        ]
        res = self.svc.ingest_frames(rows, self.policy)
        self.assertEqual(len(res.accepted), 1)
        self.assertEqual(res.accepted[0].laser_seq, 4)
        self.assertTrue(
            all(r.reason == FrameRejectionReason.OUT_OF_RANGE for r in res.rejected)
        )

    def test_duplicate_canonical_keys_deduplicated(self) -> None:
        rows = [_sample_row(seq=5, wheel_ch="W2"), _sample_row(seq=5, wheel_ch="W2")]
        res = self.svc.ingest_frames(rows, self.policy)
        self.assertEqual(len(res.accepted), 1)
        self.assertEqual(res.duplicate_key_count, 1)

    def test_sharding_is_order_invariant_and_canonical(self) -> None:
        rows = [_sample_row(seq=i, wheel_ch=f"W{(i % 4) + 1}") for i in range(1, 17)]
        res_fwd = self.svc.ingest_frames(rows, self.policy)
        res_rev = self.svc.ingest_frames(list(reversed(rows)), self.policy)
        self.assertEqual(
            [f.canonical_key for f in res_fwd.accepted],
            [f.canonical_key for f in res_rev.accepted],
        )
        for sh_a, sh_b in zip(res_fwd.shards, res_rev.shards, strict=True):
            self.assertEqual(sh_a.shard_id, sh_b.shard_id)
            self.assertEqual(
                [f.canonical_key for f in sh_a.frames],
                [f.canonical_key for f in sh_b.frames],
            )

    def test_malformed_keys_and_non_mapping_rejected(self) -> None:
        rows: list[object] = [
            _sample_row(seq=-1),
            _sample_row(mill_line=""),
            "invalid-row",
        ]
        res = self.svc.ingest_frames(rows, self.policy)  # type: ignore[arg-type]
        self.assertEqual(len(res.accepted), 0)
        self.assertEqual(len(res.rejected), 3)
        self.assertTrue(
            all(r.reason == FrameRejectionReason.MALFORMED_KEY for r in res.rejected)
        )


if __name__ == "__main__":
    unittest.main()
