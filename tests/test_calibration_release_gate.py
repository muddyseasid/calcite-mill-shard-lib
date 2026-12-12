"""Unit tests for the calibration release-gate ramp/rollback adjudicator."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
import unittest

from calcite_mill_shard.calibration_release_gate import (
    CalibrationReleaseGateService,
    LineTrialReport,
    ReleaseGuardrails,
)


def _trial(
    mill_line: str = "VRM-A",
    *,
    version_pin_held: bool = True,
    digest_matches: bool = True,
    reject_ratio: Decimal = Decimal("0.005"),
    drift: Decimal = Decimal("0.01"),
    p95: float = 12.0,
    peak: float = 256.0,
    elapsed: float = 350.0,
    accepted: int = 990,
    rejected: int = 5,
    calibration_version: str = "calib-v2",
) -> LineTrialReport:
    digest = "digest-ok" if digest_matches else "digest-bad"
    ref_d97 = Decimal("10.0")
    return LineTrialReport(
        mill_line=mill_line,
        calibration_version=calibration_version,
        sample_count=accepted + rejected,
        accepted_count=accepted,
        rejected_count=rejected,
        version_pin_held=version_pin_held,
        fold_digest=digest,
        reference_fold_digest="digest-ok",
        digest_matches=digest_matches,
        ultrafine_d97_um=ref_d97 * (Decimal("1") + drift),
        reference_ultrafine_d97_um=ref_d97,
        ultrafine_d97_drift_ratio=drift,
        p95_batch_latency_ms=p95,
        peak_memory_kib=peak,
        elapsed_ms_1000=elapsed,
    )


class TestCalibrationReleaseGate(unittest.TestCase):
    """The system, not a human switch, decides ramp versus rollback."""

    def setUp(self) -> None:
        self.gate = CalibrationReleaseGateService(ReleaseGuardrails())

    def test_clean_trial_on_every_line_ramp_decision(self) -> None:
        decision = self.gate.adjudicate([_trial("VRM-A"), _trial("VRM-B")])
        self.assertEqual(decision.decision, "RAMP")
        self.assertTrue(decision.allowed_to_ramp)
        self.assertEqual(decision.violations, ())
        self.assertEqual(decision.trial_count, 2)

    def test_version_mix_forces_rollback(self) -> None:
        decision = self.gate.adjudicate([_trial(version_pin_held=False)])
        self.assertEqual(decision.decision, "ROLLBACK")
        self.assertIn("version_pin", {v.guardrail for v in decision.violations})

    def test_digest_parity_failure_forces_rollback(self) -> None:
        decision = self.gate.adjudicate([_trial(digest_matches=False)])
        self.assertEqual(decision.decision, "ROLLBACK")
        self.assertIn("fold_digest_parity", {v.guardrail for v in decision.violations})

    def test_ultrafine_grade_drift_forces_rollback(self) -> None:
        decision = self.gate.adjudicate(
            [_trial(drift=Decimal("0.12"))]
        )
        self.assertEqual(decision.decision, "ROLLBACK")
        guardrails = {v.guardrail for v in decision.violations}
        self.assertIn("ultrafine_d97_drift", guardrails)

    def test_latency_and_memory_breach_force_rollback(self) -> None:
        decision = self.gate.adjudicate(
            [_trial(p95=99.0, peak=65_000.0, elapsed=2_500.0)]
        )
        self.assertEqual(decision.decision, "ROLLBACK")
        guardrails = {v.guardrail for v in decision.violations}
        self.assertIn("p95_latency", guardrails)
        self.assertIn("peak_memory", guardrails)
        self.assertIn("thousand_sample_elapsed", guardrails)
    def test_reject_ratio_breach_forces_rollback(self) -> None:
        decision = self.gate.adjudicate(
            [_trial(reject_ratio=Decimal("0.05"), accepted=950, rejected=50)]
        )
        self.assertEqual(decision.decision, "ROLLBACK")
        self.assertIn("reject_ratio", {v.guardrail for v in decision.violations})

    def test_decision_is_deterministic_regardless_of_trial_order(self) -> None:
        trials = [_trial("VRM-A"), _trial("VRM-B", drift=Decimal("0.2"))]
        first = self.gate.adjudicate(trials)
        second = self.gate.adjudicate(list(reversed(trials)))
        self.assertEqual(first.decision, second.decision)
        self.assertEqual(
            sorted(v.mill_line for v in first.violations),
            sorted(v.mill_line for v in second.violations),
        )

    def test_mixed_candidate_versions_force_rollback(self) -> None:
        trials = [
            _trial("VRM-A", calibration_version="calib-v2"),
            replace(_trial("VRM-B"), calibration_version="calib-v3"),
        ]
        decision = self.gate.adjudicate(trials)
        self.assertEqual(decision.decision, "ROLLBACK")
        self.assertIn(
            "candidate_version_consistency",
            {v.guardrail for v in decision.violations},
        )

    def test_rationale_records_evidence_for_audit(self) -> None:
        decision = self.gate.adjudicate([_trial(version_pin_held=False)])
        self.assertTrue(decision.rationale_lines())
        self.assertIn("trials", decision.evidence)

    def test_guardrail_thresholds_match_baseline_upper_bounds(self) -> None:
        g = self.gate.guardrails
        self.assertLessEqual(g.max_p95_batch_latency_ms, 25.0)
        self.assertLessEqual(g.max_peak_memory_kib, 32_768.0)
        # Baseline 1000-sample runtime is ~0.35s; the cap keeps ample headroom.
        self.assertLessEqual(g.max_1000_sample_elapsed_ms, 1_500.0)


if __name__ == "__main__":
    unittest.main()
