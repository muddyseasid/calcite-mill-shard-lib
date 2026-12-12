"""End-to-end pipeline tests for version pinning, rollback reconciliation, and gate."""

from __future__ import annotations

from decimal import Decimal
import json
import tempfile
import unittest
from pathlib import Path

from calcite_mill_shard.classifier_intake import MillTelemetryFrame
from calcite_mill_shard.pipeline import CalciteMillPipeline, PipelineConfig


def _frame(seq: int, version: str, *, line: str = "VRM-A") -> MillTelemetryFrame:
    return MillTelemetryFrame(
        mill_line=line,
        wheel_ch=f"W{(seq % 4) + 1}",
        laser_seq=seq,
        event_ts_ms=10_000 + seq * 100,
        rotor_rpm=Decimal("340.5"),
        grinding_pressure_mpa=Decimal("2.1"),
        air_sweep_m3h=Decimal("24500.0"),
        feed_moisture_pct=Decimal("0.85"),
        d50_um=Decimal("2.40"),
        d97_um=Decimal("9.80") + Decimal(seq) * Decimal("0.01"),
        calibration_version=version,
    )


class TestPipelineVersionLifecycle(unittest.TestCase):
    """Covers the full new/old parallel intake and emergency rollback scenario."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = str(Path(self._tmp.name) / "pipeline_ledger.sqlite3")
        self.pipeline = CalciteMillPipeline(PipelineConfig(db_path=self.db))

    def tearDown(self) -> None:
        self.pipeline.close()
        self._tmp.cleanup()

    def test_parallel_versions_never_blend_in_one_batch(self) -> None:
        frames = [_frame(1, "calib-v2"), _frame(2, "legacy-v1"), _frame(3, "calib-v2")]
        out = self.pipeline.submit_batch(
            "mixed-batch", frames, cutoff_ts_ms=100_000, calibration_version="calib-v2"
        )
        self.assertEqual(out["calibration_version"], "calib-v2")
        self.assertFalse(out["version_pin_held"])
        self.assertEqual(out["version_mix_count"], 1)
        self.assertEqual(out["summary"]["accepted_count"], 2)
        state = self.pipeline.get_ledger_state()
        run = next(r for r in state["runs"] if r["batch_key"] == "mixed-batch")
        self.assertEqual(run["calibration_version"], "calib-v2")

    def test_same_batch_key_different_version_is_conflict_not_silent_overwrite(self) -> None:
        frames_v2 = [_frame(1, "calib-v2")]
        frames_legacy = [
            MillTelemetryFrame(
                mill_line=f.mill_line, wheel_ch=f.wheel_ch, laser_seq=f.laser_seq,
                event_ts_ms=f.event_ts_ms, rotor_rpm=f.rotor_rpm,
                grinding_pressure_mpa=f.grinding_pressure_mpa, air_sweep_m3h=f.air_sweep_m3h,
                feed_moisture_pct=f.feed_moisture_pct, d50_um=f.d50_um, d97_um=f.d97_um,
                calibration_version="legacy-v1",
            )
            for f in frames_v2
        ]
        self.pipeline.submit_batch(
            "key-x", frames_v2, cutoff_ts_ms=100_000, calibration_version="calib-v2"
        )
        from calcite_mill_shard.mill_state_ledger import IdempotencyConflictError

        with self.assertRaises(IdempotencyConflictError):
            self.pipeline.submit_batch(
                "key-x", frames_legacy, cutoff_ts_ms=100_000,
                calibration_version="legacy-v1",
            )

    def test_rollback_recompute_matches_old_version_distribution_and_chain(self) -> None:
        legacy_frames_1 = [_frame(i, "legacy-v1", line="VRM-A") for i in range(1, 9)]
        legacy_frames_2 = [_frame(i, "legacy-v1", line="VRM-B") for i in range(9, 17)]
        new_frames = [_frame(i, "calib-v2", line="VRM-A") for i in range(17, 25)]

        b1 = self.pipeline.submit_batch(
            "orig-batch-1", legacy_frames_1, cutoff_ts_ms=100_000,
            calibration_version="legacy-v1",
        )
        self.pipeline.submit_batch(
            "orig-batch-2", legacy_frames_2, cutoff_ts_ms=100_000,
            calibration_version="legacy-v1",
        )
        self.pipeline.submit_batch(
            "new-batch", new_frames, cutoff_ts_ms=100_000,
            calibration_version="calib-v2",
        )

        # Emergency rollback to the last legacy checkpoint.
        rb = self.pipeline.rollback_version(target_version=b1["version_id"] + 1)
        self.assertIn(3, rb["rolled_back_versions"])

        for batch_key in ("orig-batch-1", "orig-batch-2"):
            recon = self.pipeline.reconcile_batch(batch_key)
            self.assertTrue(
                recon["distribution_match"],
                msg=f"distribution mismatch: {recon['field_matches']}",
            )
            self.assertTrue(recon["downstream_chain_match"], msg=recon["chain_detail"])
            self.assertTrue(recon["reconciled"])
            self.assertEqual(recon["calibration_version"], "legacy-v1")

    def test_reconcile_detects_divergence_when_payload_changes(self) -> None:
        frames = [_frame(i, "legacy-v1") for i in range(1, 9)]
        self.pipeline.submit_batch(
            "rec-batch", frames, cutoff_ts_ms=100_000, calibration_version="legacy-v1"
        )
        # Tamper with the retained payload to simulate an unaccounted algorithm change.
        import sqlite3

        conn = sqlite3.connect(self.db)
        try:
            row = conn.execute(
                "SELECT canonical_payload_json FROM batch_payloads WHERE batch_key = ?",
                ("rec-batch",),
            ).fetchone()
            payload = json.loads(row[0])
            payload["frames"][0][8] = "3.99"
            conn.execute(
                "UPDATE batch_payloads SET canonical_payload_json = ? WHERE batch_key = ?",
                (json.dumps(payload, sort_keys=True), "rec-batch"),
            )
            conn.commit()
        finally:
            conn.close()

        recon = self.pipeline.reconcile_batch("rec-batch")
        self.assertFalse(recon["reconciled"])
        self.assertFalse(recon["distribution_match"])

    def test_release_gate_decision_is_persisted_with_evidence(self) -> None:
        frames = [_frame(i, "calib-v2") for i in range(1, 49)]
        reference = [
            MillTelemetryFrame(
                mill_line=f.mill_line, wheel_ch=f.wheel_ch, laser_seq=f.laser_seq,
                event_ts_ms=f.event_ts_ms, rotor_rpm=f.rotor_rpm,
                grinding_pressure_mpa=f.grinding_pressure_mpa, air_sweep_m3h=f.air_sweep_m3h,
                feed_moisture_pct=f.feed_moisture_pct, d50_um=f.d50_um, d97_um=f.d97_um,
                calibration_version="legacy-v1",
            )
            for f in frames
        ]
        trial = self.pipeline.run_line_trial(
            mill_line="VRM-A",
            candidate_frames=frames,
            reference_frames=reference,
            calibration_version="calib-v2",
            cutoff_ts_ms=100_000,
        )
        decision = self.pipeline.adjudicate_release([trial], scope="VRM-A")
        self.assertEqual(decision["decision"], "RAMP")
        self.assertIsNotNone(decision["decision_id"])
        state = self.pipeline.get_ledger_state()
        self.assertEqual(len(state["release_decisions"]), 1)
        self.assertEqual(state["release_decisions"][0]["decision"], "RAMP")

    def test_rollback_decision_path_persists_violation_basis(self) -> None:
        from dataclasses import replace

        frames = [_frame(i, "calib-v2") for i in range(1, 49)]
        reference = [
            MillTelemetryFrame(
                mill_line=f.mill_line, wheel_ch=f.wheel_ch, laser_seq=f.laser_seq,
                event_ts_ms=f.event_ts_ms, rotor_rpm=f.rotor_rpm,
                grinding_pressure_mpa=f.grinding_pressure_mpa, air_sweep_m3h=f.air_sweep_m3h,
                feed_moisture_pct=f.feed_moisture_pct, d50_um=f.d50_um, d97_um=f.d97_um,
                calibration_version="legacy-v1",
            )
            for f in frames
        ]
        trial = self.pipeline.run_line_trial(
            mill_line="VRM-A",
            candidate_frames=frames,
            reference_frames=reference,
            calibration_version="calib-v2",
            cutoff_ts_ms=100_000,
        )
        bad = replace(trial, version_pin_held=False, ultrafine_d97_drift_ratio=Decimal("0.3"))
        decision = self.pipeline.adjudicate_release([bad], scope="VRM-A")
        self.assertEqual(decision["decision"], "ROLLBACK")
        guardrails = {v["guardrail"] for v in decision["violations"]}
        self.assertIn("version_pin", guardrails)
        self.assertIn("ultrafine_d97_drift", guardrails)
        self.assertTrue(decision["rationale"])


if __name__ == "__main__":
    unittest.main()
