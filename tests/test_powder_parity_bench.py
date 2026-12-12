"""Unit tests for powder_parity_bench six-mode parity, fault replay, and bench."""

from __future__ import annotations

from decimal import Decimal
import unittest

from calcite_mill_shard.powder_parity_bench import PowderParityBenchService


class TestPowderParityBench(unittest.TestCase):
    """Tests for six-mode numerical equivalence, fault-replay checks, and O(N) bench."""

    def setUp(self) -> None:
        self.bench = PowderParityBenchService(shard_count=4)

    def test_six_mode_parity_exact_match_across_all_modes(self) -> None:
        frames = self.bench.generate_mill_frames(20, seed=1509)
        report = self.bench.run_six_mode_parity(
            frames, cutoff_ts_ms=frames[-1].event_ts_ms + 5000
        )
        self.assertTrue(report.all_equal)
        self.assertEqual(report.mismatches, ())
        expected_modes = {"single", "micro", "full", "shuffled", "sharded", "padded"}
        self.assertEqual(set(report.modes.keys()), expected_modes)
        for snap in report.modes.values():
            self.assertEqual(snap.fold_digest, report.reference_fold_digest)
            self.assertEqual(snap.grad_step_digest, report.reference_grad_digest)

    def test_six_mode_parity_holds_under_large_offset_shift(self) -> None:
        frames = self.bench.generate_mill_frames(
            16, seed=1510, offset_shift=Decimal("1000000000000")
        )
        report = self.bench.run_six_mode_parity(
            frames, cutoff_ts_ms=frames[-1].event_ts_ms + 5000
        )
        self.assertTrue(report.all_equal)
        self.assertEqual(report.mismatches, ())

    def test_six_mode_parity_holds_with_different_shard_counts(self) -> None:
        frames = self.bench.generate_mill_frames(18, seed=1511)
        cutoff = frames[-1].event_ts_ms + 5000
        rep_a = self.bench.run_six_mode_parity(frames, cutoff_ts_ms=cutoff, shard_count=2)
        rep_b = self.bench.run_six_mode_parity(frames, cutoff_ts_ms=cutoff, shard_count=7)
        self.assertTrue(rep_a.all_equal)
        self.assertTrue(rep_b.all_equal)
        self.assertEqual(rep_a.reference_fold_digest, rep_b.reference_fold_digest)
        self.assertEqual(rep_a.reference_grad_digest, rep_b.reference_grad_digest)

    def test_fault_replay_suite_passes_all_six_checks(self) -> None:
        report = self.bench.run_fault_replay(db_path=":memory:")
        self.assertTrue(report.all_passed)
        self.assertEqual(len(report.checks), 6)
        for chk in report.checks:
            self.assertTrue(chk.passed, msg=f"{chk.check_name} failed: {chk.detail}")

    def test_benchmark_probe_reports_positive_metrics_and_linear_memory(self) -> None:
        probe = self.bench.run_benchmark(items=80, batches=8)
        self.assertEqual(probe.items, 80)
        self.assertEqual(probe.batches, 8)
        self.assertGreater(probe.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(probe.p95_batch_latency_ms, 0.0)
        self.assertGreater(probe.peak_memory_kib, 0.0)
        self.assertTrue(probe.memory_linear_ok)

    def test_generator_is_deterministic_for_identical_seed(self) -> None:
        a = self.bench.generate_mill_frames(10, seed=777)
        b = self.bench.generate_mill_frames(10, seed=777)
        self.assertEqual(a, b)

    def test_outlier_channel_injection_raises_target_channel_d97(self) -> None:
        frames = self.bench.generate_mill_frames(12, seed=1509, outlier_channel="W4")
        w4_d97 = [f.d97_um for f in frames if f.wheel_ch == "W4"]
        w1_d97 = [f.d97_um for f in frames if f.wheel_ch == "W1"]
        self.assertTrue(all(v > Decimal("30") for v in w4_d97))
        self.assertTrue(all(v < Decimal("15") for v in w1_d97))


if __name__ == "__main__":
    unittest.main()
