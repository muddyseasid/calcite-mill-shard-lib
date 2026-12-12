"""Deterministic release-gate adjudicator for new classifier calibration versions.

The gate replaces an all-or-nothing full-line quick cut: each mill line runs a
bounded trial, the system evaluates hard guardrails (version pin, digest parity,
reject ratio, ultrafine D97 drift, latency, memory, 1000-sample elapsed time),
and emits a single RAMP or ROLLBACK decision carrying the full evidence trail.
"""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

from calcite_mill_shard.calibration_release_gate.contracts import (
    GuardrailViolation,
    LineTrialReport,
    ReleaseGateDecision,
    ReleaseGuardrails,
)


class CalibrationReleaseGateService:
    """Evaluates per-line trials and adjudicates ramp versus rollback."""

    def __init__(self, guardrails: ReleaseGuardrails | None = None) -> None:
        self._guardrails = guardrails or ReleaseGuardrails()

    @property
    def guardrails(self) -> ReleaseGuardrails:
        return self._guardrails

    def adjudicate(
        self,
        trials: Sequence[LineTrialReport],
        scope: str = "all_lines",
    ) -> ReleaseGateDecision:
        """Apply every guardrail to every trial and return a deterministic verdict."""
        ordered = tuple(sorted(trials, key=lambda t: t.mill_line))
        candidate = ordered[0].calibration_version if ordered else "unknown"
        violations: list[GuardrailViolation] = []
        g = self._guardrails

        if len({t.calibration_version for t in ordered}) > 1:
            versions = sorted({t.calibration_version for t in ordered})
            violations.append(
                GuardrailViolation(
                    "candidate_version_consistency",
                    ",".join(sorted(t.mill_line for t in ordered)),
                    str(versions),
                    candidate,
                    "trials span multiple candidate calibration versions",
                )
            )

        if len(ordered) < g.min_lines_evaluated:
            violations.append(
                GuardrailViolation(
                    "line_coverage",
                    scope,
                    str(len(ordered)),
                    f">= {g.min_lines_evaluated}",
                    "not enough mill lines completed trials",
                )
            )

        for trial in ordered:
            violations.extend(self._evaluate_trial(trial))

        decision = "RAMP" if not violations else "ROLLBACK"
        evidence = self._build_evidence(ordered)
        return ReleaseGateDecision(
            decision=decision,
            scope=scope,
            candidate_version=candidate,
            trial_count=len(ordered),
            lines=tuple(t.mill_line for t in ordered),
            violations=tuple(violations),
            guardrails=g,
            evidence=evidence,
        )

    def _evaluate_trial(self, trial: LineTrialReport) -> list[GuardrailViolation]:
        g = self._guardrails
        out: list[GuardrailViolation] = []

        if g.require_version_pin_held and not trial.version_pin_held:
            out.append(
                GuardrailViolation(
                    "version_pin", trial.mill_line, "pin_held=False",
                    "pin_held=True", "batch mixed calibration versions (串版 risk)",
                )
            )

        if not trial.digest_matches:
            out.append(
                GuardrailViolation(
                    "fold_digest_parity", trial.mill_line,
                    trial.fold_digest[:16], trial.reference_fold_digest[:16],
                    "candidate particle-size digest differs from old-version reference",
                )
            )

        if trial.reject_ratio > g.max_reject_ratio:
            out.append(
                GuardrailViolation(
                    "reject_ratio", trial.mill_line,
                    str(trial.reject_ratio), str(g.max_reject_ratio),
                    "intake rejection rate above guardrail",
                )
            )

        if trial.ultrafine_d97_drift_ratio > g.max_ultrafine_d97_drift_ratio:
            out.append(
                GuardrailViolation(
                    "ultrafine_d97_drift", trial.mill_line,
                    str(trial.ultrafine_d97_drift_ratio),
                    str(g.max_ultrafine_d97_drift_ratio),
                    "ultrafine grade D97 moved beyond allowed drift",
                )
            )

        if trial.p95_batch_latency_ms > g.max_p95_batch_latency_ms:
            out.append(
                GuardrailViolation(
                    "p95_latency", trial.mill_line,
                    f"{trial.p95_batch_latency_ms:.3f}ms",
                    f"{g.max_p95_batch_latency_ms:.3f}ms",
                    "per-batch P95 latency exceeds old-version upper bound",
                )
            )

        if trial.peak_memory_kib > g.max_peak_memory_kib:
            out.append(
                GuardrailViolation(
                    "peak_memory", trial.mill_line,
                    f"{trial.peak_memory_kib:.2f}KiB",
                    f"{g.max_peak_memory_kib:.2f}KiB",
                    "tracemalloc peak exceeds old-version upper bound",
                )
            )

        if trial.elapsed_ms_1000 > g.max_1000_sample_elapsed_ms:
            out.append(
                GuardrailViolation(
                    "thousand_sample_elapsed", trial.mill_line,
                    f"{trial.elapsed_ms_1000:.3f}ms",
                    f"{g.max_1000_sample_elapsed_ms:.3f}ms",
                    "1000-sample sampling elapsed time exceeds old-version upper bound",
                )
            )
        return out

    @staticmethod
    def _build_evidence(trials: Sequence[LineTrialReport]) -> dict[str, object]:
        return {
            "trials": [
                {
                    "mill_line": t.mill_line,
                    "calibration_version": t.calibration_version,
                    "sample_count": t.sample_count,
                    "accepted_count": t.accepted_count,
                    "rejected_count": t.rejected_count,
                    "reject_ratio": str(t.reject_ratio),
                    "version_pin_held": t.version_pin_held,
                    "digest_matches": t.digest_matches,
                    "fold_digest": t.fold_digest,
                    "reference_fold_digest": t.reference_fold_digest,
                    "ultrafine_d97_um": str(t.ultrafine_d97_um),
                    "reference_ultrafine_d97_um": str(t.reference_ultrafine_d97_um),
                    "ultrafine_d97_drift_ratio": str(t.ultrafine_d97_drift_ratio),
                    "p95_batch_latency_ms": round(t.p95_batch_latency_ms, 3),
                    "peak_memory_kib": round(t.peak_memory_kib, 2),
                    "elapsed_ms_1000": round(t.elapsed_ms_1000, 3),
                }
                for t in trials
            ]
        }
